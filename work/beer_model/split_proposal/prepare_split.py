"""Prepare a split proposal only: no model imports, fitting, or test outcome inspection."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent.parent/'beer_data_audit'
p=pd.read_csv(SOURCE/'beer_purchases.csv',dtype={'Customer_ID':str})
c=pd.read_csv(SOURCE/'customer_complaints.csv',dtype={'Customer_ID':str})
bad=p.Customer_ID.str.contains('[eE]',regex=True)
bad_rows=int(bad.sum())
p=p.loc[~bad].copy()
p['date']=pd.to_datetime(p.Date,format='%m/%d/%Y')
c['record_date']=pd.to_datetime(c.Date,format='%m/%d/%Y')
end=p.date.max()
# Monthly snapshot proposal, same day of month as the prior final test.
# Start after a full year of source history; stop before incomplete follow-up.
dates=pd.date_range('2020-08-01','2024-02-01',freq='MS')+pd.Timedelta(days=7)
assert all(t+pd.Timedelta(days=180)<=end for t in dates)
cohorts={}
count=[]
for t in dates:
    last=p[p.date<=t].groupby('Customer_ID').date.max()
    ids=last[(t-last).dt.days<180].index
    recorded=set(c[c.record_date<=t].Customer_ID)
    cohort=pd.DataFrame({'Customer_ID':ids})
    cohort['prediction_date']=t
    cohort['has_record_before_cutoff']=cohort.Customer_ID.isin(recorded).astype(int)
    cohorts[t]=cohort
    count.append({'date':t,'n':len(cohort),'no_prior_record':int(cohort.has_record_before_cutoff.eq(0).sum())})

counts=pd.DataFrame(count)
options=[]
for val_start in dates:
    train_dates=dates[dates+pd.Timedelta(days=180)<val_start]
    if len(train_dates)<3:
        continue
    for test_start in dates[dates>val_start]:
        val_dates=dates[(dates>=val_start)&(dates+pd.Timedelta(days=180)<test_start)]
        test_dates=dates[dates>=test_start]
        if len(val_dates)<2 or len(test_dates)<2:
            continue
        ns=[int(counts[counts.date.isin(ds)].n.sum()) for ds in [train_dates,val_dates,test_dates]]
        ratio=np.array(ns)/sum(ns)
        options.append({'train_dates':train_dates,'validation_dates':val_dates,'test_dates':test_dates,
            'counts':ns,'ratios':ratio.tolist(),'distance':float(np.abs(ratio-np.array([.64,.16,.20])).sum()),
            'n_used_cutoffs':len(train_dates)+len(val_dates)+len(test_dates)})
best=sorted(options,key=lambda x:(x['distance'],-x['n_used_cutoffs']))[0]
# Boundary search used sample counts only, never outcomes or model performance.
train_end=best['train_dates'][-1]
h=c[c.record_date<=train_end]
sig=h.groupby('Customer_ID').record_date.agg(lambda s:tuple(sorted(s)))
long=sig[sig.map(len)>=10]
freq=long.value_counts()
shared=set(freq[freq>1].index)
excluded={cid for cid,key in long.items() if key in shared}

used=set()
frames=[]
summaries=[]
for split,key in [('train','train_dates'),('validation','validation_dates'),('test','test_dates')]:
    ds=best[key]
    used.update(ds)
    df=pd.concat([cohorts[t] for t in ds],ignore_index=True)
    df['split']=split
    df['excluded_by_training_known_template']=df.Customer_ID.isin(excluded).astype(int)
    df['outcome_window_start']=df.prediction_date+pd.Timedelta(days=1)
    df['outcome_window_end']=df.prediction_date+pd.Timedelta(days=180)
    frames.append(df)
    for scenario,frame in [('included',df),('excluded_training_known',df[df.excluded_by_training_known_template.eq(0)])]:
        quiet=frame[frame.has_record_before_cutoff.eq(0)]
        summaries.append({'split':split,'scenario':scenario,'rows':len(frame),'unique_customers':int(frame.Customer_ID.nunique()),
            'no_prior_record_rows':len(quiet),'no_prior_record_unique_customers':int(quiet.Customer_ID.nunique()),
            'cutoff_count':len(ds),'first_cutoff':str(ds[0].date()),'last_cutoff':str(ds[-1].date()),
            'earliest_outcome_start':str((ds[0]+pd.Timedelta(days=1)).date()),
            'latest_outcome_end':str((ds[-1]+pd.Timedelta(days=180)).date())})
allrows=pd.concat(frames,ignore_index=True)
summary=pd.DataFrame(summaries)
summary['scenario_total_rows']=summary.groupby('scenario').rows.transform('sum')
summary['fraction']=summary.rows/summary.scenario_total_rows
summary.to_csv(ROOT/'split_summary.csv',index=False)
allrows.to_csv(ROOT/'proposed_membership_no_outcomes.csv',index=False)
cutoff_rows=[]
for row in count:
    t=row['date']
    split=next((s for s,k in [('train','train_dates'),('validation','validation_dates'),('test','test_dates')] if t in best[k]),'purged_gap')
    cutoff_rows.append({'prediction_date':str(t.date()),'split':split,'rows':row['n'],'no_prior_record_rows':row['no_prior_record'],
        'outcome_start':str((t+pd.Timedelta(days=1)).date()),'outcome_end':str((t+pd.Timedelta(days=180)).date())})
pd.DataFrame(cutoff_rows).to_csv(ROOT/'cutoff_calendar.csv',index=False)
assert not allrows.duplicated(['Customer_ID','prediction_date']).any()
assert best['train_dates'][-1]+pd.Timedelta(days=180)<best['validation_dates'][0]
assert best['validation_dates'][-1]+pd.Timedelta(days=180)<best['test_dates'][0]
assert best['test_dates'][-1]+pd.Timedelta(days=180)<=end
purged=counts[~counts.date.isin(used)]
customers={split:set(allrows[allrows.split==split].Customer_ID) for split in ['train','validation','test']}
manifest={'status':'proposal_only_awaiting_user_approval_no_training','unit':'customer x monthly cutoff, eighth day of month; not source transactions or disjoint customers',
    'target_ratios':[.64,.16,.20],'actual_included_ratios':best['ratios'],'candidate_boundary_pairs':len(options),
    'selection_rule':'minimize total absolute deviation from .64/.16/.20 after purging, using cohort counts only; retain complete monthly cutoffs',
    'source_date_min':str(p.date.min().date()),'source_date_max':str(end.date()),'source_purchase_rows_after_quarantine':len(p),
    'quarantined_purchase_rows':bad_rows,'monthly_cutoffs_considered':len(dates),'used_cutoffs':best['n_used_cutoffs'],
    'purged_cutoffs':len(purged),'purged_rows':int(purged.n.sum()),'purged_dates':[str(t.date()) for t in purged.date],
    'training_known_template_id_count':len(excluded),'template_detection_cutoff':str(train_end.date()),
    'cutoffs':{k:[str(t.date()) for t in best[k]] for k in ['train_dates','validation_dates','test_dates']},
    'source_sha256':{n:hashlib.sha256((SOURCE/n).read_bytes()).hexdigest() for n in ['beer_purchases.csv','customer_complaints.csv']},
    'customer_overlap':{'train_and_validation':len(customers['train']&customers['validation']),
        'train_and_test':len(customers['train']&customers['test']),'validation_and_test':len(customers['validation']&customers['test'])},
    'limitations':['Same existing customer may occur at multiple cutoffs; this is time validation, not new-customer validation.',
        'Within each split the 180-day outcome windows of monthly cutoffs overlap; rows are not independent customers.',
        'Fixed split boundaries also used for template-exclusion comparison; ratios then change.',
        '2024-02-08 overlaps the previously inspected test; this is not a wholly new independent external test.',
        'No churn labels, scores or performance metrics were computed or examined by this script.']}
(ROOT/'split_proposal.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
print(summary.to_string(index=False))
print(json.dumps(manifest,indent=2,ensure_ascii=False))
