"""Approved diagnostic + exactly 12 basic models. No tuning, no test access.

Compare D180/H180 vs D90/H180, both on recency<90 at identical train/val
cutoffs. All-customer vs observed-no-complaint-record-only training.
"""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import importlib.util
import json
import math
import hashlib
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
PREP=ROOT.parent/'steps_01_07'
OLD=ROOT.parent/'steps_08_14'
SOURCE=ROOT.parent.parent/'beer_data_audit'
for d in ['prepared','models','scores','tables','figures']:
    (ROOT/d).mkdir(exist_ok=True)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


prep=module('definition_feature_builder',PREP/'prepare_and_eda.py')
prior=module('definition_estimator_builder',OLD/'run_comparison.py')
SEED=20261029
CHECKS=[]


def check(name,ok,detail=''):
    assert ok,name
    CHECKS.append({'check':name,'passed':bool(ok),'detail':detail})


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')


def csv(frame,name):
    frame.to_csv(ROOT/'tables'/name,index=False,encoding='utf-8-sig')


def event_table(p,days):
    d=p[['Customer_ID','date']].drop_duplicates().sort_values(['Customer_ID','date']).copy()
    d['next_purchase']=d.groupby('Customer_ID').date.shift(-1)
    d['event_date']=d.date+pd.Timedelta(days=days)
    e=d[(d.next_purchase.isna() | d.next_purchase.gt(d.event_date)) & d.event_date.le(p.date.max())].copy()
    e['D']=days
    return e


def labels(events,ids,t,horizon=180):
    candidates=events[events.event_date.gt(t)&events.event_date.le(t+pd.Timedelta(days=horizon))]
    first=candidates.groupby('Customer_ID').event_date.min().reindex(ids)
    return first.notna().to_numpy(dtype='int8'),first.to_numpy()


def label_tests():
    t=pd.Timestamp('2022-01-01')
    # A buys on exact threshold; B returns after threshold; C starts a NEW gap
    # after cutoff; E has 2 D90 events in horizon. All eligible at cutoff.
    records={
        'A':[-30,60,150,240], 'B':[-30,61,151,241],
        'C':[-30,10,250], 'D':[-89,300], 'E':[-89,2,94,300],
    }
    toy=pd.DataFrame([(cid,t+pd.Timedelta(days=n)) for cid,values in records.items() for n in values],columns=['Customer_ID','date'])
    ids=pd.Index(list(records))
    y90,_=labels(event_table(toy,90),ids,t)
    y180,_=labels(event_table(toy,180),ids,t)
    check('D90 exact-day purchase, later return, new future gap and multiple-event labels',y90.tolist()==[0,1,1,1,1])
    check('D180 same-horizon toy labels',y180.tolist()==[0,0,0,1,0])


def prepare():
    proposal=json.loads((ROOT.parent/'split_proposal/split_proposal.json').read_text(encoding='utf-8'))
    p=pd.read_csv(SOURCE/'beer_purchases.csv',dtype={'Customer_ID':str})
    c=pd.read_csv(SOURCE/'customer_complaints.csv',dtype={'Customer_ID':str})
    bad=~p.Customer_ID.str.fullmatch(r'\d+')
    check('Same 54 damaged-ID rows quarantined',int(bad.sum())==54)
    p=p[~bad].copy()
    p['date']=pd.to_datetime(p.Date,format='%m/%d/%Y')
    c['record_date']=pd.to_datetime(c.Date,format='%m/%d/%Y')
    check('Source hashes unchanged',all(hashlib.sha256((SOURCE/n).read_bytes()).hexdigest()==v for n,v in proposal['source_sha256'].items()))
    events={d:event_table(p,d) for d in [180,90]}
    label_tests()
    frames=[]
    for split,key in [('train','train_dates'),('validation','validation_dates')]:
        for date in proposal['cutoffs'][key]:
            t=pd.Timestamp(date)
            raw=prep.features_asof(p,c,t)
            raw=raw[raw.recency_days.lt(90)].copy()
            ids=pd.Index(raw.Customer_ID)
            for d in [180,90]:
                raw[f'y_D{d}'],raw[f'event_D{d}']=labels(events[d],ids,t)
            raw['prediction_date'],raw['split']=t,split
            raw['outcome_start']=t+pd.Timedelta(days=1)
            raw['outcome_end']=t+pd.Timedelta(days=180)
            check(f'D180 positives contained in D90 positives {date}',raw.y_D180.le(raw.y_D90).all())
            frames.append(raw)
            print('PREPARED',split,date,len(raw),'common eligible rows',flush=True)
    frame=pd.concat(frames,ignore_index=True)
    for split in ['train','validation']:
        part=frame[frame.split.eq(split)]
        oldrows=pd.read_csv(PREP/f'prepared/included/rows_{split}.csv.gz',dtype={'Customer_ID':str})
        oldx=np.load(PREP/f'prepared/included/X_{split}_tree.npz')
        rec=oldx['X'][:,oldx['feature_names'].tolist().index('recency_days')]
        mask=rec<90
        oldy=pd.read_csv(PREP/f'prepared/included/y_{split}.csv.gz').target_churn_180.to_numpy()[mask]
        check(split+' common membership matches previous approved rows',
              oldrows.loc[mask,'Customer_ID'].tolist()==part.Customer_ID.tolist()
              and oldrows.loc[mask,'prediction_date'].tolist()==part.prediction_date.dt.strftime('%Y-%m-%d').tolist())
        check(split+' D180 generic events reproduce previous labels',np.array_equal(oldy,part.y_D180.to_numpy()))
    check('Train outcomes end before validation begins',frame.loc[frame.split.eq('train'),'outcome_end'].max()<frame.loc[frame.split.eq('validation'),'prediction_date'].min())
    check('All H180 windows observed',frame.outcome_end.max()<=p.date.max())
    check('No duplicate customer-cutoff keys',not frame.duplicated(['Customer_ID','prediction_date']).any())
    for date in [proposal['cutoffs']['train_dates'][-1],proposal['cutoffs']['validation_dates'][0]]:
        t=pd.Timestamp(date)
        full=prep.features_asof(p,c,t)
        trunc=prep.features_asof(p[p.date.le(t)],c[c.record_date.le(t)],t)
        pd.testing.assert_frame_equal(full,trunc)
        check('Feature future-truncation invariance '+date,True)
    frame.to_csv(ROOT/'prepared/common_snapshots_train_validation.csv.gz',index=False)
    diagnosis(p,frame,proposal)
    return frame,proposal


def diagnosis(p,frame,proposal):
    train=frame[frame.split.eq('train')]
    train_end=train.prediction_date.max()
    audit_end=frame.loc[frame.split.eq('validation'),'prediction_date'].min()-pd.Timedelta(days=1)
    ids=set(train.Customer_ID)
    hist=p[p.date.le(train_end)&p.Customer_ID.isin(ids)]
    d=hist[['Customer_ID','date']].drop_duplicates().sort_values(['Customer_ID','date'])
    d['gap']=d.groupby('Customer_ID').date.diff().dt.days
    gaps=d.gap.dropna()
    med=d.groupby('Customer_ID').gap.median().dropna()
    summaries=[]
    for name,s in [('observed_purchase_intervals',gaps),('customer_median_observed_interval',med)]:
        summaries.append({'unit':name,'n':len(s),'median':float(s.median()),'p25':float(s.quantile(.25)),
                          'p75':float(s.quantile(.75)),'p90':float(s.quantile(.9)),
                          'fraction_gt90':float(s.gt(90).mean()),'fraction_gt180':float(s.gt(180).mean())})
    csv(pd.DataFrame(summaries),'training_purchase_interval_diagnostics.csv')
    audited=p[p.date.le(audit_end)&p.Customer_ID.isin(ids)]
    returns=[]
    for duration in [180,90]:
        ev=event_table(audited,duration)
        ev=ev[ev.event_date.ge(train.prediction_date.min())&ev.event_date.le(audit_end-pd.Timedelta(days=90))].copy()
        # Every included event has a full 90 days of follow-up BEFORE validation.
        delta=(ev.next_purchase-ev.event_date).dt.days
        for followup in [30,60,90]:
            count=int(delta.between(1,followup).sum())
            returns.append({'D':duration,'followup_days':followup,'fully_observed_events':len(ev),
                            'unique_customers':int(ev.Customer_ID.nunique()),'returned_events':count,
                            'return_fraction':count/len(ev) if len(ev) else None,
                            'event_start':str(train.prediction_date.min().date()),
                            'latest_eligible_event':str((audit_end-pd.Timedelta(days=90)).date()),
                            'observation_end':str(audit_end.date())})
    csv(pd.DataFrame(returns),'training_mature_event_return_diagnostics.csv')
    status=[]
    for split in ['train','validation']:
        data=frame[frame.split.eq(split)]
        for subset,sub in [('all',data),('quiet',data[data.has_record_before_cutoff.eq(0)])]:
            for duration in [180,90]:
                yy=sub[f'y_D{duration}']
                status.append({'split':split,'subset':subset,'D':duration,'H':180,'rows':len(sub),
                               'unique_customers':int(sub.Customer_ID.nunique()),'positive_rows':int(yy.sum()),
                               'positive_fraction':float(yy.mean()),
                               'unique_positive_customers':int(sub.loc[yy.eq(1),'Customer_ID'].nunique()),
                               'first_cutoff':str(sub.prediction_date.min().date()),'last_cutoff':str(sub.prediction_date.max().date()),
                               'outcome_start':str(sub.outcome_start.min().date()),'outcome_end':str(sub.outcome_end.max().date())})
    csv(pd.DataFrame(status),'cohort_and_target_summary.csv')
    transitions=[]
    for split in ['train','validation']:
        data=frame[frame.split.eq(split)&frame.has_record_before_cutoff.eq(0)]
        grouped=data.groupby(['y_D180','y_D90']).size()
        transitions.extend({'split':split,'y_D180':int(a),'y_D90':int(b),'rows':int(n)} for (a,b),n in grouped.items())
    csv(pd.DataFrame(transitions),'quiet_label_transition.csv')


def matrices(frame):
    names=json.loads((OLD/'feature_plans.json').read_text(encoding='utf-8'))['deduplicated30']
    oldparams=json.loads((PREP/'prepared/included/preprocessing_parameters.json').read_text(encoding='utf-8'))
    rawcols=[f for f in names if not f.endswith('__missing')]
    logs=[f for f in oldparams['log1p_columns'] if f in rawcols]
    val=frame[frame.split.eq('validation')&frame.has_record_before_cutoff.eq(0)].copy().reset_index(drop=True)
    result={}
    for regime in ['all_customers','quiet_only']:
        tr=frame[frame.split.eq('train')].copy()
        if regime=='quiet_only':
            tr=tr[tr.has_record_before_cutoff.eq(0)].copy()
        tr=tr.reset_index(drop=True)
        logtrain=tr[rawcols].copy()
        for col in logs:
            logtrain[col]=np.log1p(logtrain[col])
        med=logtrain.median()
        check(regime+' training imputation statistics available',med.notna().all())
        def transform(data):
            x=data[rawcols].copy()
            for col in logs:
                x[col]=np.log1p(x[col])
            x=x.fillna(med)
            x['gap_std__missing']=data.gap_std.isna().astype(int)
            return x[names]
        tree_tr,tree_val=transform(tr),transform(val)
        mean,scale=tree_tr.mean(),tree_tr.std(ddof=0).replace(0,1)
        counts=tr.Customer_ID.value_counts()
        w=1/tr.Customer_ID.map(counts)
        w=w/w.mean()
        check(regime+' customer total train weights equal',np.allclose(pd.DataFrame({'id':tr.Customer_ID,'w':w}).groupby('id').w.sum(),len(tr)/tr.Customer_ID.nunique()))
        data={'train_rows':tr,'validation_rows':val,'weight':w.to_numpy(),'names':names,
              'train_tree':tree_tr.to_numpy(),'validation_tree':tree_val.to_numpy(),
              'train_LR':((tree_tr-mean)/scale).to_numpy(),'validation_LR':((tree_val-mean)/scale).to_numpy()}
        for key in ['train_tree','validation_tree','train_LR','validation_LR']:
            check(regime+' finite '+key,np.isfinite(data[key]).all())
        dump(ROOT/'prepared'/f'{regime}_preprocessing.json',{'names':names,'log1p':logs,'median':med.to_dict(),
              'LR_mean':mean.to_dict(),'LR_scale':scale.to_dict(),'fit_scope':'this regime train only; shared across D90 and D180',
              'constant_features_kept_for_fixed_30_comparison':[f for f in names if tree_tr[f].nunique()==1]})
        result[regime]=data
    check('Same validation membership for all/quiet training',result['all_customers']['validation_rows'].Customer_ID.equals(result['quiet_only']['validation_rows'].Customer_ID))
    return result,val


def metrics(rows,y,scores,tie,groups,base_selected=None):
    selected=np.zeros(len(y),bool)
    monthly=[]
    for date,idx in groups:
        k=math.ceil(.2*len(idx))
        top=idx[np.lexsort((tie[idx],-scores[idx]))[:k]]
        selected[top]=True
        hits=int(y[top].sum())
        positives=int(y[idx].sum())
        rate=positives/len(idx)
        monthly.append({'prediction_date':date,'n':len(idx),'positive_rows':positives,'positive_fraction':rate,
                        'selected':k,'hits':hits,'precision':hits/k,'recall':hits/positives,
                        'Lift':(hits/k)/rate,'AP':float(average_precision_score(y[idx],scores[idx]))})
    m=pd.DataFrame(monthly)
    u=int(rows.loc[selected&(y==1),'Customer_ID'].nunique())
    total={'rows':len(y),'positive_rows':int(y.sum()),'positive_fraction':float(y.mean()),
           'unique_customers':int(rows.Customer_ID.nunique()),
           'selected':int(selected.sum()),'hits':int(y[selected].sum()),'unique_hit_customers':u,
           'precision':float(y[selected].mean()),'recall':float(y[selected].sum()/y.sum()),
           'Lift':float(y[selected].mean()/y.mean()),'AP':float(average_precision_score(y,scores)),
           'ROC_AUC':float(roc_auc_score(y,scores))}
    if base_selected is not None:
        basehits=int(y[base_selected].sum())
        bu=int(rows.loc[base_selected&(y==1),'Customer_ID'].nunique())
        total.update(baseline_hits=basehits,baseline_unique_hit_customers=bu,
                     delta_hits=total['hits']-basehits,delta_unique_hit_customers=u-bu)
        model_ids=set(rows.loc[selected&(y==1),'Customer_ID'])
        base_ids=set(rows.loc[base_selected&(y==1),'Customer_ID'])
        total['model_only_unique_hit_customers']=len(model_ids-base_ids)
        total['recency_only_unique_hit_customers']=len(base_ids-model_ids)
        check('Unique-hit net equals gained minus lost',len(model_ids-base_ids)-len(base_ids-model_ids)==u-bu)
        for row,(_,idx) in zip(monthly,groups):
            bh=int(y[idx][base_selected[idx]].sum())
            row['baseline_hits']=bh
            row['delta_hits']=row['hits']-bh
        m=pd.DataFrame(monthly)
        total['worst_month_delta']=int(m.delta_hits.min())
        total['months_better']=int(m.delta_hits.gt(0).sum())
        total['months_worse']=int(m.delta_hits.lt(0).sum())
    return m,total,selected


def run_models(data,val):
    tie=np.array([int.from_bytes(hashlib.sha256(f'{SEED}:{cid}'.encode()).digest()[:8],'big') for cid in val.Customer_ID],dtype=np.uint64)
    groups=[(str(t.date()),np.flatnonzero(val.prediction_date.eq(t).to_numpy())) for t in sorted(val.prediction_date.unique())]
    base_score=val.recency_days.to_numpy(dtype=float)
    summaries=[]
    monthly=[]
    baseline=[]
    baseline_monthly=[]
    for duration in [180,90]:
        y=val[f'y_D{duration}'].to_numpy(dtype=int)
        bm,bt,bs=metrics(val,y,base_score,tie,groups)
        bt.update(D=duration,H=180)
        bm['D'],bm['H']=duration,180
        baseline.append(bt)
        baseline_monthly.append(bm)
        for regime,ds in data.items():
            for family,params in prior.DEFAULTS.items():
                key=f'D{duration}_{regime}_{family}'
                meta=ROOT/'scores'/f'{key}.json'
                if meta.exists():
                    r=json.loads(meta.read_text(encoding='utf-8'))
                    m=pd.read_csv(ROOT/'scores'/f'{key}_monthly.csv')
                else:
                    model=prior.estimator(family,params)
                    kind='LR' if family=='LR' else 'tree'
                    start=time.time()
                    print('FIT',key,params,flush=True)
                    with threadpool_limits(limits=4):
                        model.fit(ds['train_'+kind],ds['train_rows'][f'y_D{duration}'],sample_weight=ds['weight'])
                        scores=model.predict_proba(ds['validation_'+kind])[:,1]
                    m,r,selected=metrics(val,y,scores,tie,groups,bs)
                    r.update(D=duration,H=180,regime=regime,family=family,parameters=params,
                             feature_count=30,train_rows=len(ds['train_rows']),
                             train_customers=int(ds['train_rows'].Customer_ID.nunique()),
                             fit_seconds=round(time.time()-start,3),
                             LR_iterations=int(model.n_iter_.max()) if family=='LR' else None)
                    m['D'],m['H'],m['regime'],m['family']=duration,180,regime,family
                    np.savez_compressed(ROOT/'scores'/f'{key}.npz',scores=scores,selected=selected,baseline_selected=bs)
                    joblib.dump({'model':model,'features':ds['names'],'definition':{'D':duration,'H':180},
                                 'regime':regime,'train_only':True},ROOT/'models'/f'{key}.joblib',compress=1)
                    dump(meta,r)
                    m.to_csv(ROOT/'scores'/f'{key}_monthly.csv',index=False)
                    print('DONE',key,'unique delta',r['delta_unique_hit_customers'],'hit delta',r['delta_hits'],
                          'sec',r['fit_seconds'],flush=True)
                summaries.append(r)
                monthly.append(m)
                csv(pd.DataFrame(summaries),'model_progress.csv')
    summary=pd.DataFrame(summaries)
    csv(summary,'basic_model_total_comparison.csv')
    csv(pd.concat(monthly,ignore_index=True),'basic_model_monthly_comparison.csv')
    csv(pd.DataFrame(baseline),'recency_baseline_total.csv')
    csv(pd.concat(baseline_monthly,ignore_index=True),'recency_baseline_monthly.csv')
    check('Exactly twelve basic predictive fits available',len(summary)==12 and len(list((ROOT/'models').glob('*.joblib')))==12)
    check('No LR iteration-limit convergence failure',summary.loc[summary.family.eq('LR'),'LR_iterations'].lt(3000).all())
    return summary


def main():
    start=time.time()
    frame,proposal=prepare()
    data,val=matrices(frame)
    settings={'scope':'diagnostics and 12 basic models only; await joint D decision before tuning',
              'D':[180,90],'H':180,'common_eligibility':'recency_days < 90, both train and validation',
              'train_cutoffs':proposal['cutoffs']['train_dates'],'validation_cutoffs':proposal['cutoffs']['validation_dates'],
              'feature_variant':'deduplicated30','defaults':prior.DEFAULTS,
              'complete_model_parameters':{f:prior.estimator(f,p).get_params() for f,p in prior.DEFAULTS.items()},
              'primary_metric':'net unique true-positive customers relative to recency ranking',
              'secondary_order':['sum monthly additional hits','worst monthly additional hits','AP','simpler setting'],
              'customer_weights':'inverse appearances within each regime train, normalized mean one',
              'test_access':False,'tuning':False,'seed':SEED,
              'return_diagnostics':'events from first training cutoff, with 90-day follow-up completed before first validation cutoff'}
    dump(ROOT/'execution_settings.json',settings)
    summary=run_models(data,val)
    check('Identical evaluation budgets across all twelve models',summary.selected.nunique()==1 and summary.rows.nunique()==1)
    csv(pd.DataFrame(CHECKS),'verification_checks.csv')
    manifest={'status':'diagnostics_and_12_basics_complete_awaiting_joint_definition_decision',
              'fits':12,'tuning_performed':False,'test_evaluated':False,'definition_finalized':False,
              'feature_count':30,'validation_rows':len(val),'validation_customers':int(val.Customer_ID.nunique()),
              'verification_checks_passed':len(CHECKS),'wall_seconds':round(time.time()-start,2),
              'limitations':['Same fixed validation period used for prior experiments and current definition comparison.',
                            'Different D values change labels and prevalence; raw precision or AP cannot decide business validity.',
                            'Observed gaps are not a verified normative purchase cycle; return after event is reentry, not labeling error.',
                            'Real collection provenance and complaint receipt/processing semantics remain unverified.',
                            'Common recency<90 cohort differs from prior D180 recency<180 evaluation; gains not directly comparable.',
                            'Monthly repeated contacts were not suppressed; unique hits deduplicate positive-hit customers across cutoffs.']}
    dump(ROOT/'run_manifest.json',manifest)
    print(summary[['D','regime','family','hits','delta_hits','unique_hit_customers','delta_unique_hit_customers','AP']].to_string(index=False),flush=True)
    print('COMPLETE',json.dumps(manifest,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
