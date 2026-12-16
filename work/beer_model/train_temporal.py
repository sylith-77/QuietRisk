"""Temporal churn study. Run with the workspace .venv Python; outputs stay here."""
from pathlib import Path
import hashlib
import json
import math
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, precision_score, recall_score, fbeta_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'beer_data_audit'
SEED=20261029
TRAIN_DATES=['2020-08-07','2021-02-08','2021-08-07','2022-02-08','2022-08-07']
VAL_DATE='2023-02-08'
TEST_DATE='2024-02-08'
CAT=['Customer_Tier','Customer_Segment']

def read_source():
    p=pd.read_csv(SOURCE/'beer_purchases.csv',dtype={'Customer_ID':str})
    c=pd.read_csv(SOURCE/'customer_complaints.csv',dtype={'Customer_ID':str})
    bad=p.Customer_ID.str.contains('[eE]',regex=True)
    p.loc[bad].to_csv(ROOT/'quarantined_purchase_ids.csv',index=False)
    p=p.loc[~bad].copy()
    assert p.Customer_ID.str.fullmatch(r'\d+').all() and c.Customer_ID.str.fullmatch(r'\d+').all()
    p['date']=pd.to_datetime(p.Date,format='%m/%d/%Y',errors='raise')
    c['record_date']=pd.to_datetime(c.Date,format='%m/%d/%Y',errors='raise')
    return p,c,int(bad.sum())

def repeated_ids(c,cutoff=None):
    h=c if cutoff is None else c[c.record_date<=pd.Timestamp(cutoff)]
    sig=h.groupby('Customer_ID').record_date.agg(lambda s:tuple(sorted(s)))
    long=sig[sig.map(len)>=10]
    freq=long.value_counts()
    shared=set(freq[freq>1].index)
    return {cid for cid,key in long.items() if key in shared}

def snapshot(p,c,date):
    t=pd.Timestamp(date)
    h=p[p.date<=t].copy()
    days=h[['Customer_ID','date']].drop_duplicates().sort_values(['Customer_ID','date'])
    last=days.groupby('Customer_ID').date.max()
    ids=last[(t-last).dt.days<180].index
    x=pd.DataFrame(index=ids)
    x['prediction_date']=t
    x['recency_days']=(t-last.reindex(ids)).dt.days
    x['tenure_days']=(t-days.groupby('Customer_ID').date.min().reindex(ids)).dt.days
    x['lifetime_purchase_days']=days.groupby('Customer_ID').size().reindex(ids,fill_value=0)
    x['lifetime_spend']=h.groupby('Customer_ID').Revenues.sum().reindex(ids,fill_value=0)
    gaps=days.groupby('Customer_ID').date.diff().dt.days
    gapframe=days.assign(gap=gaps)
    for stat in ['median','mean','std']:
        x['gap_'+stat]=getattr(gapframe.groupby('Customer_ID').gap,stat)().reindex(ids)
    x['recency_to_median_gap']=x.recency_days/(x.gap_median.fillna(180).clip(lower=1))
    for window in [30,90,180,365]:
        recent=h[h.date>t-pd.Timedelta(days=window)]
        recent_days=days[days.date>t-pd.Timedelta(days=window)]
        x[f'purchase_days_{window}']=recent_days.groupby('Customer_ID').size().reindex(ids,fill_value=0)
        x[f'spend_{window}']=recent.groupby('Customer_ID').Revenues.sum().reindex(ids,fill_value=0)
    prior_days=days[(days.date>t-pd.Timedelta(days=180))&(days.date<=t-pd.Timedelta(days=90))]
    prior_spend=h[(h.date>t-pd.Timedelta(days=180))&(h.date<=t-pd.Timedelta(days=90))]
    x['purchase_days_previous90']=prior_days.groupby('Customer_ID').size().reindex(ids,fill_value=0)
    x['spend_previous90']=prior_spend.groupby('Customer_ID').Revenues.sum().reindex(ids,fill_value=0)
    x['frequency_ratio90']=(x.purchase_days_90+1)/(x.purchase_days_previous90+1)
    x['spend_ratio90']=(x.spend_90+1)/(x.spend_previous90+1)
    recent=h[h.date>t-pd.Timedelta(days=180)]
    for category in ['Beer','Snacks','Accessories']:
        x['category_spend180_'+category]=recent[recent.Category==category].groupby('Customer_ID').Revenues.sum().reindex(ids,fill_value=0)
    digital=recent[recent.Purchase_Channel=='Digital'].groupby('Customer_ID').size()
    total=recent.groupby('Customer_ID').size()
    x['digital_row_share180']=digital.reindex(ids,fill_value=0)/total.reindex(ids).clip(lower=1)
    known=h.sort_values('date').groupby('Customer_ID')[CAT].last()
    for col in CAT:
        x[col]=known[col].reindex(ids)
    x['has_record_before_cutoff']=x.index.isin(set(c[c.record_date<=t].Customer_ID)).astype(int)
    # White-listed columns above are all computed from h and records <=t.
    next_buy=p[p.date>t].groupby('Customer_ID').date.min().reindex(ids)
    event_date=last.reindex(ids)+pd.Timedelta(days=180)
    x['target_churn_180']=(next_buy.isna()|(next_buy>event_date)).astype(int)
    x['event_date_if_churn']=event_date.where(x.target_churn_180==1)
    x['next_purchase_after_cutoff']=next_buy
    x['reentered_after_event']=((x.target_churn_180==1)&next_buy.notna()).astype(int)
    x.index.name='Customer_ID'
    return x.reset_index()

def metric(y,s,threshold=None):
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=float)
    k=max(1,math.ceil(len(y)*.2))
    top=np.argsort(-s,kind='stable')[:k]
    hits=int(y[top].sum()); rate=float(y.mean())
    result={'n':len(y),'churners':int(y.sum()),'prevalence':rate,'AP':float(average_precision_score(y,s)),
        'ROC_AUC':float(roc_auc_score(y,s)),'top20_n':k,'top20_hits':hits,'top20_precision':hits/k,
        'top20_recall':hits/int(y.sum()),'top20_lift':(hits/k)/rate}
    if threshold is not None:
        pred=s>=threshold
        result.update(threshold=float(threshold),precision=float(precision_score(y,pred,zero_division=0)),
            recall=float(recall_score(y,pred,zero_division=0)),F2=float(fbeta_score(y,pred,beta=2,zero_division=0)),flagged=int(pred.sum()))
    return result

def choose_threshold(y,s):
    precision,recall,thresholds=precision_recall_curve(y,s)
    f2=5*precision[:-1]*recall[:-1]/np.maximum(4*precision[:-1]+recall[:-1],1e-15)
    return float(thresholds[np.argmax(f2)])

def estimator(name,numeric):
    pre=ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)],sparse_threshold=0)
    models={
        'LogisticRegression':LogisticRegression(C=1,max_iter=2000,random_state=SEED),
        'RandomForest':RandomForestClassifier(n_estimators=350,min_samples_leaf=15,max_features=.8,n_jobs=4,random_state=SEED),
        'HistGradientBoosting':HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=15,learning_rate=.05,l2_regularization=1,early_stopping=False,random_state=SEED),
    }
    return Pipeline([('preprocess',pre),('model',models[name])])

def fit(model,frame,features):
    # Each training customer contributes total weight 1, despite repeated historical snapshots.
    counts=frame.Customer_ID.value_counts()
    weights=1/frame.Customer_ID.map(counts).to_numpy()
    weights=weights/weights.mean()
    return model.fit(frame[features],frame.target_churn_180,model__sample_weight=weights)

def main():
    p,c,bad=read_source()
    snapshots={d:snapshot(p,c,d) for d in TRAIN_DATES+[VAL_DATE,TEST_DATE]}
    for d in TRAIN_DATES:
        assert pd.Timestamp(d)+pd.Timedelta(days=180)<pd.Timestamp(VAL_DATE)
    assert pd.Timestamp(VAL_DATE)+pd.Timedelta(days=180)<pd.Timestamp(TEST_DATE)
    assert pd.Timestamp(TEST_DATE)+pd.Timedelta(days=180)<=p.date.max()
    forbidden={'Customer_ID','prediction_date','target_churn_180','event_date_if_churn','next_purchase_after_cutoff','reentered_after_event'}
    features=[col for col in snapshots[VAL_DATE] if col not in forbidden]
    numeric=[col for col in features if col not in CAT]
    # A future-data perturbation must leave eligibility and every feature unchanged.
    t=pd.Timestamp(VAL_DATE)
    truncated=snapshot(p[p.date<=t],c[c.record_date<=t],VAL_DATE)
    pd.testing.assert_frame_equal(snapshots[VAL_DATE][['Customer_ID']+features],truncated[['Customer_ID']+features])
    frozen=repeated_ids(c,TRAIN_DATES[-1]); retrospective=repeated_ids(c)
    scenarios={'included':set(),'excluded_training_known':frozen,'excluded_full_history_diagnostic':retrospective}
    train=pd.concat([snapshots[d] for d in TRAIN_DATES],ignore_index=True)
    val=snapshots[VAL_DATE]; test=snapshots[TEST_DATE]
    selection=[]; thresholds={};models=['LogisticRegression','RandomForest','HistGradientBoosting']
    for scenario,excluded in scenarios.items():
        tr=train[~train.Customer_ID.isin(excluded)]
        va=val[~val.Customer_ID.isin(excluded)]
        q=va.has_record_before_cutoff.eq(0)
        for name in models:
            model=fit(estimator(name,numeric),tr,features)
            scores=model.predict_proba(va[features])[:,1]
            thresholds[(scenario,name)]=choose_threshold(va.loc[q,'target_churn_180'],scores[q])
            m=metric(va.loc[q,'target_churn_180'],scores[q],thresholds[(scenario,name)])
            selection.append({'scenario':scenario,'model':name,**m})
            print('validation',scenario,name,'AP',round(m['AP'],4),flush=True)
    selection_df=pd.DataFrame(selection)
    selection_df.to_csv(ROOT/'validation_model_comparison.csv',index=False)
    selected=selection_df[selection_df.scenario=='included'].sort_values('AP',ascending=False).iloc[0].model
    # Freeze family and parameters across all scenarios, so exclusions are the only training-data change.
    print('selected_family',selected,flush=True)
    result=[];predictions=[];metadata=[]
    for scenario,excluded in scenarios.items():
        tr=train[~train.Customer_ID.isin(excluded)]
        va=val[~val.Customer_ID.isin(excluded)]
        te=test[~test.Customer_ID.isin(excluded)].copy()
        final_train=pd.concat([tr,va],ignore_index=True)
        model=fit(estimator(selected,numeric),final_train,features)
        te['score']=model.predict_proba(te[features])[:,1]
        te['scenario']=scenario
        te['threshold']=thresholds[(scenario,selected)]
        predictions.append(te)
        for subset,mask in [('all',np.ones(len(te),dtype=bool)),('no_prior_record',te.has_record_before_cutoff.eq(0))]:
            result.append({'scenario':scenario,'model':selected,'subset':subset,**metric(te.loc[mask,'target_churn_180'],te.loc[mask,'score'],thresholds[(scenario,selected)])})
        metadata.append({'scenario':scenario,'excluded_customer_ids':len(excluded),'train_snapshots_rows':len(tr),'train_unique_customers':int(tr.Customer_ID.nunique()),'validation_rows':len(va),'final_fit_rows':len(final_train),'test_rows':len(te),'test_no_record':int(te.has_record_before_cutoff.eq(0).sum())})
        joblib.dump({'model':model,'features':features,'threshold':thresholds[(scenario,selected)],'definition':'180 consecutive purchase-free days; Date treated only as recorded date'},ROOT/f'model_{scenario}.joblib')
    quiet=test[test.has_record_before_cutoff.eq(0)].copy()
    baseline_scores=quiet.recency_days.to_numpy()/180
    baseline_threshold=choose_threshold(val.loc[val.has_record_before_cutoff.eq(0),'target_churn_180'],val.loc[val.has_record_before_cutoff.eq(0),'recency_days']/180)
    result.append({'scenario':'recency_baseline','model':'RecencyRanking','subset':'no_prior_record',**metric(quiet.target_churn_180,baseline_scores,baseline_threshold)})
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_csv(ROOT/'test_predictions_with_outcomes.csv',index=False)
    pd.DataFrame(result).to_csv(ROOT/'test_metrics.csv',index=False)
    for d,frame in snapshots.items():
        frame.to_csv(ROOT/f'snapshot_{d}.csv',index=False)
    # Paired customer bootstrap on the identical quiet test population.
    included=pred[(pred.scenario=='included')&pred.has_record_before_cutoff.eq(0)].set_index('Customer_ID')
    bootstrap=[];rng=np.random.default_rng(SEED)
    for scenario in ['excluded_training_known','excluded_full_history_diagnostic']:
        other=pred[(pred.scenario==scenario)&pred.has_record_before_cutoff.eq(0)].set_index('Customer_ID')
        ids=included.index.intersection(other.index)
        a=included.loc[ids];b=other.loc[ids];y=a.target_churn_180.to_numpy()
        deltas=[]
        for _ in range(600):
            ix=rng.integers(0,len(ids),len(ids))
            deltas.append(average_precision_score(y[ix],b.score.to_numpy()[ix])-average_precision_score(y[ix],a.score.to_numpy()[ix]))
        bootstrap.append({'comparison':scenario+' minus included','common_customers':len(ids),'delta_AP':float(average_precision_score(y,b.score)-average_precision_score(y,a.score)),'paired_bootstrap_95_interval':np.quantile(deltas,[.025,.975]).tolist(),'replicates':600})
    manifest={'seed':SEED,'train_dates':TRAIN_DATES,'validation_date':VAL_DATE,'test_date':TEST_DATE,'outcome_days':180,'selected_family':selected,'feature_columns':features,'quarantined_purchase_rows':bad,'scenarios':metadata,'paired_comparison':bootstrap,'source_sha256':{name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in ['beer_purchases.csv','customer_complaints.csv']},'versions':{'python':platform.python_version(),'pandas':pd.__version__,'sklearn':sklearn.__version__},'limitations':['Real collection and Date semantics not verified.','No prior record does not establish no filed complaint.','Full-history exclusion is retrospective sensitivity only.','Same customers may recur across earlier time snapshots, reflecting existing-customer deployment; not new-customer generalization.','Scores are not independently probability-calibrated.','Prediction and ranking evaluation do not demonstrate causal retention effects.'],'checks':{'no_future_features':True,'training_outcomes_mature_before_validation':True,'validation_outcomes_mature_before_test':True,'test_has_full_followup':True}}
    (ROOT/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(pd.DataFrame(result).to_string(index=False),flush=True)
    print(json.dumps(bootstrap,indent=2),flush=True)

if __name__=='__main__':
    main()
