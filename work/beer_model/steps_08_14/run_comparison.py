"""Approved stages 8-14. Existing fixed temporal validation only; NEVER read test files.

Fit 37-feature baselines, compare training-defined feature reductions, tune the
selected common feature set on included data, transfer settings to excluded data.
"""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import hashlib
import itertools
import json
import math
import time
import html
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent
PREP=ROOT.parent/'steps_01_07'
for d in ['models','scores','tables','figures']:
    (ROOT/d).mkdir(exist_ok=True)
SEED=20261029
FONT=Path('C:/Windows/Fonts/malgun.ttf')
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams['axes.unicode_minus']=False
START=time.time()
HISTORY=[]
DATA={}


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')


def csv(df,name):
    df.to_csv(ROOT/'tables'/name,index=False,encoding='utf-8-sig')


def load():
    for scenario in ['included','excluded_training_known']:
        p=PREP/'prepared'/scenario
        pars=json.loads((p/'preprocessing_parameters.json').read_text(encoding='utf-8'))
        names=pars['features_after_preprocessing']
        data={'names':names}
        for split in ['train','validation']:
            rows=pd.read_csv(p/f'rows_{split}.csv.gz',dtype={'Customer_ID':str},parse_dates=['prediction_date'])
            y=pd.read_csv(p/f'y_{split}.csv.gz').target_churn_180.to_numpy(dtype=int)
            assert len(y)==len(rows)
            mask=np.ones(len(rows),bool) if split=='train' else rows.has_record_before_cutoff.eq(0).to_numpy()
            data[split+'_rows']=rows.loc[mask].reset_index(drop=True)
            data['y_'+split]=y[mask]
            for kind in ['LR','tree']:
                saved=np.load(p/f'X_{split}_{kind}.npz')
                assert saved['feature_names'].tolist()==names
                data[f'{split}_{kind}']=saved['X'][mask]
        data['weight']=data['train_rows'].sample_weight.to_numpy()
        DATA[scenario]=data
    a,b=DATA.values()
    assert a['names']==b['names']
    pd.testing.assert_frame_equal(a['validation_rows'],b['validation_rows'])
    assert np.array_equal(a['y_validation'],b['y_validation'])
    rows=a['validation_rows']
    tie=np.array([int.from_bytes(hashlib.sha256(f'{SEED}:{cid}'.encode()).digest()[:8],'big') for cid in rows.Customer_ID],dtype=np.uint64)
    groups=[(str(t.date()),np.flatnonzero(rows.prediction_date.eq(t).to_numpy())) for t in sorted(rows.prediction_date.unique())]
    return a['names'],rows,a['y_validation'],tie,groups


def ranking(y,scores,tie,groups):
    result=[]
    selected=np.zeros(len(y),bool)
    for date,idx in groups:
        k=math.ceil(.2*len(idx))
        top=idx[np.lexsort((tie[idx],-scores[idx]))[:k]]
        selected[top]=True
        hits=int(y[top].sum())
        result.append({'prediction_date':date,'n':len(idx),'churn_events':int(y[idx].sum()),
                       'selected':k,'hits':hits,'precision':hits/k,'recall':hits/int(y[idx].sum()),
                       'AP':float(average_precision_score(y[idx],scores[idx])),
                       'ROC_AUC':float(roc_auc_score(y[idx],scores[idx]))})
    monthly=pd.DataFrame(result)
    total={'n':len(y),'churn_events':int(y.sum()),'selected':int(monthly.selected.sum()),
           'hits':int(monthly.hits.sum()),'precision':float(monthly.hits.sum()/monthly.selected.sum()),
           'recall':float(monthly.hits.sum()/y.sum()),'AP':float(average_precision_score(y,scores)),
           'ROC_AUC':float(roc_auc_score(y,scores)),
           'macro_monthly_AP':float(monthly.AP.mean())}
    return monthly,total,selected


def vif(x,names):
    z=(x-x.mean(0))/x.std(0)
    corr=z.T@z/len(z)
    eig,vec=np.linalg.eigh(corr)
    good=eig>1e-9
    null=(vec[:,~good]**2).sum(1)
    values=np.where(null>1e-8,np.inf,((vec[:,good]**2)/eig[good]).sum(1))
    return pd.Series(values,index=names)


def feature_plans(names):
    redundant=pd.read_csv(PREP/'collinearity/proposed_redundancy_removals.csv')
    keep30=[n for n in names if n not in set(redundant.feature)]
    plans={'original37':names,'deduplicated30':keep30,
           'cadence29':[n for n in keep30 if n!='gap_mean']}
    reasons=[]
    for _,r in redundant.iterrows():
        reasons.append({'variant':'deduplicated30','removed_feature':r.feature,'reason':r.reason,'uses_target':False})
    reasons.append({'variant':'cadence29','removed_feature':'gap_mean',
                    'reason':'Retain robust purchase-gap median; assess removal of correlated mean','uses_target':False})
    current=keep30.copy()
    protected={'recency_days','recency_to_median_gap','has_record_before_cutoff'}
    x=DATA['included']['train_LR']
    trace=[]
    for step in range(len(keep30)):
        values=vif(x[:,[names.index(n) for n in current]],current)
        if values.max()<=10:
            break
        candidates=values.drop(index=list(protected & set(current)))
        drop=candidates.sort_values(ascending=False,kind='stable').index[0]
        trace.append({'step':step+1,'removed_feature':drop,'VIF_at_removal':float(values[drop]),
                      'maximum_VIF_before_removal':float(values.max())})
        current.remove(drop)
        reasons.append({'variant':'vif_compact','removed_feature':drop,
                        'reason':f'Train-only greedy VIF reduction; VIF at removal {values[drop]:.3f}; retain recency, personal cadence delay and record flag',
                        'uses_target':False})
    assert vif(x[:,[names.index(n) for n in current]],current).max()<=10
    plans['vif_compact']=current
    csv(pd.DataFrame(trace),'VIF_reduction_trace.csv')
    csv(pd.DataFrame(reasons),'feature_removal_reasons.csv')
    csv(pd.concat([pd.DataFrame({'variant':v,'feature':f,'VIF':vif(x[:,[names.index(n) for n in f]],f).to_numpy()})
                   for v,f in plans.items() if v!='original37'],ignore_index=True),'VIF_by_variant.csv')
    dump(ROOT/'feature_plans.json',plans)
    return plans


DEFAULTS={
 'LR':{'C':1.0},
 'HistGB':{'learning_rate':.05,'max_leaf_nodes':15,'l2_regularization':1},
 'RF':{'max_depth':None,'min_samples_leaf':30,'max_features':.5},
}
GRIDS={
 'LR':[{'C':c} for c in [.01,.1,1,10,100]],
 'HistGB':[dict(zip(['learning_rate','max_leaf_nodes','l2_regularization'],v))
           for v in itertools.product([.03,.05],[7,15,31],[1,10])],
 'RF':[dict(zip(['max_depth','min_samples_leaf','max_features'],v))
       for v in itertools.product([8,None],[10,30,80],[.5,1.0])],
}


def estimator(family,params):
    if family=='LR':
        return LogisticRegression(C=params['C'],l1_ratio=0,solver='lbfgs',max_iter=3000,
                                  tol=1e-4,class_weight=None,random_state=SEED)
    if family=='HistGB':
        return HistGradientBoostingClassifier(**params,max_iter=300,min_samples_leaf=50,
                       early_stopping=False,random_state=SEED,class_weight=None)
    return RandomForestClassifier(**params,n_estimators=400,criterion='gini',bootstrap=True,
                oob_score=False,n_jobs=4,random_state=SEED,class_weight=None)


def simplicity(family,params):
    if family=='LR':
        return (params['C'],)
    if family=='HistGB':
        return (params['max_leaf_nodes'],-params['l2_regularization'],params['learning_rate'])
    return (params['max_depth'] if params['max_depth'] is not None else 999,
            -params['min_samples_leaf'],params['max_features'])


def fit_one(scenario,family,variant,params,plans,names,y,tie,groups,base_monthly):
    token=json.dumps([scenario,family,variant,params],sort_keys=True)
    key=hashlib.sha256(token.encode()).hexdigest()[:16]
    meta_path=ROOT/'scores'/f'{key}.json'
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding='utf-8'))
    data=DATA[scenario]
    idx=[names.index(f) for f in plans[variant]]
    kind='LR' if family=='LR' else 'tree'
    model=estimator(family,params)
    before=time.time()
    print('FIT',scenario,family,variant,params,flush=True)
    with threadpool_limits(limits=4):
        model.fit(data['train_'+kind][:,idx],data['y_train'],sample_weight=data['weight'])
        scores=model.predict_proba(data['validation_'+kind][:,idx])[:,1]
    monthly,total,selected=ranking(y,scores,tie,groups)
    monthly['delta_hits_vs_recency']=monthly.hits.to_numpy()-base_monthly.hits.to_numpy()
    total['delta_hits_vs_recency']=int(monthly.delta_hits_vs_recency.sum())
    total['worst_month_delta']=int(monthly.delta_hits_vs_recency.min())
    total['months_better']=int(monthly.delta_hits_vs_recency.gt(0).sum())
    total['months_worse']=int(monthly.delta_hits_vs_recency.lt(0).sum())
    result={'key':key,'scenario':scenario,'family':family,'variant':variant,'feature_count':len(idx),
            'parameters':params,'fit_seconds':round(time.time()-before,3),**total,
            'LR_iterations':int(model.n_iter_.max()) if family=='LR' else None}
    np.savez_compressed(ROOT/'scores'/f'{key}.npz',scores=scores,selected=selected)
    monthly.to_csv(ROOT/'scores'/f'{key}_monthly.csv',index=False)
    joblib.dump({'estimator':model,'features':plans[variant],'scenario':scenario,'parameters':params,
                 'training_scope':'train only; validation never refit; test untouched'},ROOT/'models'/f'{key}.joblib',compress=1)
    dump(meta_path,result)
    print('DONE',family,variant,'hits',total['hits'],'delta',total['delta_hits_vs_recency'],
          'AP',round(total['AP'],4),'sec',result['fit_seconds'],flush=True)
    return result


def choose(results):
    return sorted(results,key=lambda r:(-r['delta_hits_vs_recency'],-r['worst_month_delta'],-r['AP'],
                    simplicity(r['family'],r['parameters']),r['feature_count'],r['variant']))[0]


def importance(baselines,plans,names,y,tie,groups,base_monthly):
    # Jointly permute related columns within each monthly cutoff, no predictive refits.
    grouping={
        'recency':['recency_days'], 'observed_tenure':['tenure_days'],
        'lifetime':['lifetime_purchase_days','lifetime_spend'],
        'purchase_cadence':['gap_median','gap_mean','gap_std','gap_available','gap_median__missing','gap_mean__missing','gap_std__missing'],
        'personal_cadence_delay':['recency_to_median_gap','recency_to_median_gap__missing'],
        'activity30':['purchase_days_30','spend_30'],
        'activity90_and_previous90':['purchase_days_90','spend_90','purchase_days_previous90','spend_previous90'],
        'activity180':['purchase_days_180','spend_180'],
        'activity365':['purchase_days_365','spend_365'],
        'activity_changes':['frequency_change90','frequency_ratio90','frequency_previous90_zero',
                            'spend_change90','spend_ratio90','spend_previous90_zero',
                            'frequency_ratio90__missing','spend_ratio90__missing'],
        'composition':['category_share180_Beer','category_share180_Snacks','category_share180_Accessories','category_count180'],
        'digital_channel':['digital_row_share180'],'record_status':['has_record_before_cutoff'],
    }
    assert sorted(sum(grouping.values(),[]))==sorted(names)
    path=ROOT/'tables/grouped_permutation_importance.csv'
    if path.exists():
        return
    records=[]
    individual=[]
    for family in ['LR','HistGB','RF']:
        result=baselines[family]
        model=joblib.load(ROOT/'models'/f'{result["key"]}.joblib')['estimator']
        kind='LR' if family=='LR' else 'tree'
        original=DATA['included']['validation_'+kind]
        if family=='LR':
            individual += [{'family':family,'feature':n,'value':float(v),'meaning':'standardized log-odds coefficient; correlated variables share effects'}
                           for n,v in zip(names,model.coef_[0])]
        elif family=='RF':
            individual += [{'family':family,'feature':n,'value':float(v),'meaning':'impurity importance; supplementary, may favor particular variables'}
                           for n,v in zip(names,model.feature_importances_)]
        for group,cols in grouping.items():
            indices=[names.index(f) for f in cols]
            for repeat in range(3):
                rng=np.random.default_rng(SEED+repeat)
                perm=original.copy()
                for _,ix in groups:
                    order=rng.permutation(ix)
                    perm[np.ix_(ix,indices)]=original[np.ix_(order,indices)]
                with threadpool_limits(limits=4):
                    scores=model.predict_proba(perm)[:,1]
                _,metrics,_=ranking(y,scores,tie,groups)
                records.append({'family':family,'group':group,'repeat':repeat+1,
                                'hit_drop':result['hits']-metrics['hits'],'AP_drop':result['AP']-metrics['AP']})
            print('IMPORTANCE',family,group,flush=True)
    csv(pd.DataFrame(records),'grouped_permutation_importance.csv')
    csv(pd.DataFrame(individual),'individual_importance_supplement.csv')
    agg=pd.DataFrame(records).groupby(['family','group']).agg(hit_drop_mean=('hit_drop','mean'),
                hit_drop_min=('hit_drop','min'),hit_drop_max=('hit_drop','max'),AP_drop_mean=('AP_drop','mean')).reset_index()
    csv(agg,'grouped_permutation_importance_summary.csv')


def bootstrap(finals,rows,y,tie,groups,base_scores):
    path=ROOT/'tables/customer_cluster_bootstrap.csv'
    if path.exists():
        return pd.read_csv(path)
    ids,unique=pd.factorize(rows.Customer_ID,sort=True)
    n=len(unique)
    sorted_base=[idx[np.lexsort((tie[idx],-base_scores[idx]))] for _,idx in groups]
    orders={r['key']:[idx[np.lexsort((tie[idx],-np.load(ROOT/'scores'/f'{r["key"]}.npz')['scores'][idx]))]
                       for _,idx in groups] for r in finals}
    deltas={r['key']:[] for r in finals}
    rng=np.random.default_rng(SEED)
    def hits(order,counts,k):
        multiplicity=counts[ids[order]]
        cum=np.cumsum(multiplicity)
        pos=int(np.searchsorted(cum,k,side='left'))
        if pos>=len(order):
            return int(np.dot(multiplicity,y[order]))
        before=0 if pos==0 else int(cum[pos-1])
        return int(np.dot(multiplicity[:pos],y[order[:pos]])+(k-before)*y[order[pos]])
    for repeat in range(2000):
        counts=np.bincount(rng.integers(0,n,size=n),minlength=n)
        budgets=[math.ceil(.2*int(counts[ids[idx]].sum())) for _,idx in groups]
        base=sum(hits(order,counts,k) for order,k in zip(sorted_base,budgets))
        for key,modelorders in orders.items():
            value=sum(hits(order,counts,k) for order,k in zip(modelorders,budgets))
            deltas[key].append(value-base)
    records=[]
    for r in finals:
        delta=np.array(deltas[r['key']])
        records.append({'key':r['key'],'family':r['family'],'scenario':r['scenario'],
                        'delta_hits_observed':r['delta_hits_vs_recency'],
                        'cluster_bootstrap_95_low':float(np.quantile(delta,.025)),
                        'cluster_bootstrap_95_high':float(np.quantile(delta,.975)),
                        'resamples':2000,'unique_customers':n,
                        'interpretation':'exploratory selected-validation estimate, not independent confirmation'})
    result=pd.DataFrame(records)
    csv(result,'customer_cluster_bootstrap.csv')
    return result


def main():
    names,rows,y,tie,groups=load()
    plans=feature_plans(names)
    baseline_scores=DATA['included']['validation_tree'][:,names.index('recency_days')]
    base_monthly,base_total,base_selected=ranking(y,baseline_scores,tie,groups)
    csv(base_monthly,'recency_baseline_monthly.csv')
    dump(ROOT/'recency_baseline_total.json',base_total)
    frozen={'status':'approved_run_stages_8_to_14','seed':SEED,'feature_plans':plans,'grids':GRIDS,'defaults':DEFAULTS,
            'fixed_model_parameters':{'LR':{'l1_ratio':0,'solver':'lbfgs','max_iter':3000,'tol':.0001,'class_weight':None},
                 'HistGB':{'max_iter':300,'min_samples_leaf':50,'early_stopping':False,'class_weight':None},
                 'RF':{'n_estimators':400,'criterion':'gini','bootstrap':True,'oob_score':False,'n_jobs':4,'class_weight':None}},
            'selection':['total additional top20 hits','worst-month additional hits','pooled validation AP','simpler configuration'],
            'feature_plan_selection':'same ranking criterion on included defaults; one common plan for three model families',
            'exclusion_comparison':'transfer included-selected settings, no independent excluded optimization',
            'test_access':'none','bootstrap':2000,'importance':'grouped within-month permutation, three repeats',
            'VIF_threshold':10,'VIF_rule':'training only, protect recency, personal-cadence delay and record flag'}
    dump(ROOT/'approved_execution_settings.json',frozen)
    baseline_results={}
    all_results=[]
    for family in DEFAULTS:
        for scenario in DATA:
            r=fit_one(scenario,family,'original37',DEFAULTS[family],plans,names,y,tie,groups,base_monthly)
            all_results.append(r)
            if scenario=='included':
                baseline_results[family]=r
    csv(pd.DataFrame(all_results),'stage08_09_baseline37.csv')
    importance(baseline_results,plans,names,y,tie,groups,base_monthly)
    # Stage 11-12: compare train-defined reduced sets at unchanged defaults.
    included_candidates=list(baseline_results.values())
    for variant in plans:
        if variant=='original37':
            continue
        for family in DEFAULTS:
            r=fit_one('included',family,variant,DEFAULTS[family],plans,names,y,tie,groups,base_monthly)
            included_candidates.append(r)
            all_results.append(r)
    selected_feature_result=choose(included_candidates)
    selected_variant=selected_feature_result['variant']
    dump(ROOT/'stage12_feature_choice.json',{'selected_variant':selected_variant,
          'selection_result':selected_feature_result,'criterion':frozen['selection'],
          'note':'Training-defined feature candidates; validation-based shared-plan choice. No causal or independent performance claim.'})
    csv(pd.DataFrame(included_candidates),'stage11_12_feature_comparison_included.csv')
    # Transfer each default feature experiment to excluded condition for direct paired comparison.
    for r in included_candidates:
        rr=fit_one('excluded_training_known',r['family'],r['variant'],r['parameters'],plans,names,y,tie,groups,base_monthly)
        all_results.append(rr)
    print('SELECTED COMMON FEATURE PLAN',selected_variant,len(plans[selected_variant]),flush=True)
    # Stage 13: exactly the approved 5/12/12 grids on included training data.
    tuned=[]
    for family,grid in GRIDS.items():
        for params in grid:
            r=fit_one('included',family,selected_variant,params,plans,names,y,tie,groups,base_monthly)
            tuned.append(r)
            all_results.append(r)
            csv(pd.DataFrame(tuned),'stage13_tuning_progress.csv')
    winners={family:choose([r for r in tuned if r['family']==family]) for family in GRIDS}
    finals=[]
    for family,r in winners.items():
        finals.append(r)
        transferred=fit_one('excluded_training_known',family,selected_variant,r['parameters'],plans,names,y,tie,groups,base_monthly)
        finals.append(transferred)
        all_results.append(transferred)
    winner=choose(list(winners.values()))
    # Stage 14 reporting only. A validation winner is not a finalized model.
    boot=bootstrap(finals,rows,y,tie,groups,baseline_scores)
    monthly=[]
    totals=[]
    for r in finals:
        part=pd.read_csv(ROOT/'scores'/f'{r["key"]}_monthly.csv')
        part['family'],part['scenario'],part['variant']=r['family'],r['scenario'],r['variant']
        part['baseline_hits']=base_monthly.hits.to_numpy()
        monthly.append(part)
        score=np.load(ROOT/'scores'/f'{r["key"]}.npz')
        selected=score['selected']
        quiet=rows.copy()
        quiet['target_churn_180']=y
        quiet['score']=score['scores']
        quiet['selected_top20']=selected
        quiet['selected_recency_top20']=base_selected
        quiet['family'],quiet['scenario']=r['family'],r['scenario']
        quiet.to_csv(ROOT/'scores'/f'validation_predictions_{r["family"]}_{r["scenario"]}.csv.gz',index=False)
        total=dict(r)
        total['unique_selected_churn_customers']=int(rows.loc[selected & (y==1),'Customer_ID'].nunique())
        total['baseline_unique_selected_churn_customers']=int(rows.loc[base_selected & (y==1),'Customer_ID'].nunique())
        total['delta_unique_selected_churn_customers']=total['unique_selected_churn_customers']-total['baseline_unique_selected_churn_customers']
        total['relative_hits_gain_percent']=100*r['delta_hits_vs_recency']/base_total['hits']
        totals.append(total)
    monthly=pd.concat(monthly,ignore_index=True)
    csv(monthly,'stage14_monthly_top20_comparison.csv')
    totals=pd.DataFrame(totals).merge(boot[['key','cluster_bootstrap_95_low','cluster_bootstrap_95_high']],on='key')
    csv(totals,'stage14_total_top20_comparison.csv')
    all_unique={r['key']:r for r in all_results}
    csv(pd.DataFrame(all_unique.values()),'all_fits.csv')
    dump(ROOT/'validation_leader.json',{'stage':'14 only; no final model decision','included_validation_leader':winner,
                                       'family_winners':winners,'test_evaluated':False})
    manifest={'status':'completed_through_stage14_awaiting_joint_decision_15_or_2',
              'predictive_fit_count':len(all_unique),'wall_seconds':round(time.time()-START,2),
              'test_files_read':False,'test_scores_computed':False,'final_model_confirmed':False,
              'selected_common_feature_variant':selected_variant,'feature_count':len(plans[selected_variant]),
              'baseline_total':base_total,'validation_leader':winner,
              'training_customers':{s:int(d['train_rows'].Customer_ID.nunique()) for s,d in DATA.items()},
              'validation_quiet_rows':len(rows),'validation_quiet_unique_customers':int(rows.Customer_ID.nunique()),
              'source_preparation_manifest_sha256':hashlib.sha256((PREP/'run_manifest.json').read_bytes()).hexdigest(),
              'limitations':['Model/feature/hyperparameter selection reused this validation set; reported gains are exploratory.',
                            'Same customer may occur in multiple validation months; bootstrap clustered by customer.',
                            'Customer churn here is purchase-free event, not observed contract cancellation.',
                            'Real collection provenance and complaint receipt-date meaning remain unverified.',
                            'No test evaluation performed; some future test dates were inspected in a prior experiment.']}
    dump(ROOT/'run_manifest.json',manifest)
    print('COMPLETE THROUGH 14',json.dumps(manifest,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
