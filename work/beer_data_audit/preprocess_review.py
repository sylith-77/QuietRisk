"""As-of preprocessing feasibility audit. No model fitting; Date semantics remain unresolved."""
from pathlib import Path
import hashlib
import json
from decimal import Decimal
import pandas as pd

root = Path(__file__).resolve().parent
p = pd.read_csv(root/'beer_purchases.csv', dtype={'Customer_ID': str})
c = pd.read_csv(root/'customer_complaints.csv', dtype={'Customer_ID': str})
p['raw_customer_id']=p.Customer_ID
ambiguous_ids = p.Customer_ID.str.contains(r'[eE]',regex=True)
p.loc[ambiguous_ids].to_csv(root/'purchase_id_precision_review.csv',index=False)
ambiguous_rows=int(ambiguous_ids.sum())
# Scientific-notation IDs may have lost digits upstream. Do not invent missing digits.
p=p.loc[~ambiguous_ids].copy()
p['Customer_ID']=p.Customer_ID.map(lambda x: str(Decimal(x).quantize(Decimal('1'))))
p['purchase_date'] = pd.to_datetime(p.Date, format='%m/%d/%Y', errors='raise')
c['complaint_record_date'] = pd.to_datetime(c.Date, format='%m/%d/%Y', errors='raise')
assert p.Customer_ID.str.fullmatch(r'\d+').all() and c.Customer_ID.str.fullmatch(r'\d+').all()
purchase_days = p[['Customer_ID','purchase_date']].drop_duplicates()
signatures = c.groupby('Customer_ID').complaint_record_date.agg(lambda x: tuple(sorted(x)))
long = signatures[signatures.map(len) >= 10]
frequencies = long.value_counts()
shared = set(frequencies[frequencies > 1].index)
flagged_ids = {cid for cid, sig in long.items() if sig in shared}
template_group = {
    cid: 'template_' + hashlib.sha256('|'.join(str(d.date()) for d in sig).encode()).hexdigest()[:16]
    for cid, sig in long.items() if sig in shared
}
all_time_complainants = set(c.Customer_ID)
out = {'assumptions': [
    'complaint_record_date is a neutral name: no claim that Date means receipt or resolution.',
    'has_record_before_cutoff=0 means no observed record by cutoff, not proven absence of a filed complaint.',
    'Target is onset of a 180-day purchase gap among customers not already inactive at cutoff.',
    'Future purchases are used only for outcome and reentry evaluation.',
    'Template identifiers are quality/splitting diagnostics from the full file; never model predictors. For operational validation, construct groups within permitted data access or use this only as a retrospective leakage diagnostic.',
], 'quarantined_scientific_id_purchase_rows':ambiguous_rows, 'purchase_window_end': str(p.purchase_date.max().date()), 'complaint_date_checks': {
    'month_end_fraction': float(c.complaint_record_date.dt.is_month_end.mean()),
    'weekend_fraction': float((c.complaint_record_date.dt.dayofweek >= 5).mean()),
    'unique_dates': int(c.complaint_record_date.nunique()),
}, 'cutoffs': []}
out['schema_warning']={
    'asof_candidate_input_columns':['recency_days','has_record_before_cutoff'],
    'target_column':'target_churn_180',
    'never_use_as_predictors':['Customer_ID','prediction_date','possible_churn_event_date','next_purchase_after_cutoff','reentered_after_churn','suspicious_template_history','retrospective_split_group'],
    'not_a_trained_or_validated_model':True,
    'additional_purchase_features_should_be_computed_only_from_purchases_at_or_before_cutoff':True,
}
frames=[]
for cutoff_text in ['2023-02-08','2023-08-07','2024-02-08']:
    cutoff = pd.Timestamp(cutoff_text)
    assert cutoff + pd.Timedelta(days=180) <= p.purchase_date.max()
    last = purchase_days[purchase_days.purchase_date<=cutoff].groupby('Customer_ID').purchase_date.max()
    last = last[(cutoff-last).dt.days < 180]
    df = last.rename('last_purchase_date').to_frame()
    df['recency_days']=(cutoff-df.last_purchase_date).dt.days
    df['prediction_date']=cutoff
    df['possible_churn_event_date']=df.last_purchase_date+pd.Timedelta(days=180)
    next_buy = purchase_days[purchase_days.purchase_date>cutoff].groupby('Customer_ID').purchase_date.min()
    df['next_purchase_after_cutoff']=df.index.map(next_buy)
    df['target_churn_180']=(df.next_purchase_after_cutoff.isna() | (df.next_purchase_after_cutoff>df.possible_churn_event_date)).astype(int)
    df['reentered_after_churn']=((df.target_churn_180==1)&df.next_purchase_after_cutoff.notna()).astype(int)
    known = set(c[c.complaint_record_date<=cutoff].Customer_ID)
    df['has_record_before_cutoff']=df.index.isin(known).astype(int)
    df['suspicious_template_history']=df.index.isin(flagged_ids).astype(int)
    df['retrospective_split_group']=[template_group.get(cid,'customer_'+cid) for cid in df.index]
    df.index.name='Customer_ID'
    frames.append(df.reset_index())
    quiet = df[df.has_record_before_cutoff==0]
    record_counts=c[c.complaint_record_date<=cutoff].groupby('Customer_ID').size()
    binary_from_months = set(c[c.complaint_record_date<=cutoff][['Customer_ID','complaint_record_date']].assign(month=lambda x:x.complaint_record_date.dt.to_period('M')).drop_duplicates(['Customer_ID','month']).Customer_ID)
    assert known == binary_from_months
    sensitivity=[]
    for lag in [0,30,60,90]:
        # Hypothetical receipt=record_date-lag. Future records may enter: NEVER operational features.
        hypothetical = set(c[c.complaint_record_date<=cutoff+pd.Timedelta(days=lag)].Customer_ID)
        q=df[~df.index.isin(hypothetical)]
        sensitivity.append({'assumed_delay_days':lag,'no_hypothetical_prior_complaint':len(q),'target_churn_events':int(q.target_churn_180.sum()),'customers_changed_from_zero_delay':len(quiet)-len(q),'retrospective_only_uses_future_records_if_lag_positive':lag>0})
    safe = df[df.suspicious_template_history==0]
    out['cutoffs'].append({'prediction_date':cutoff_text,'at_risk_customers':len(df),'target_churn_events':int(df.target_churn_180.sum()),'no_record_by_cutoff':len(quiet),'no_record_and_churn':int(quiet.target_churn_180.sum()),'no_record_churn_then_reentry':int(quiet.reentered_after_churn.sum()),'customers_removed_by_template_exclusion':len(df)-len(safe),'no_record_by_cutoff_after_template_exclusion':int((safe.has_record_before_cutoff==0).sum()),'no_record_churn_after_template_exclusion':int(safe.loc[safe.has_record_before_cutoff==0,'target_churn_180'].sum()),'raw_record_count_max_in_cohort':int(record_counts.reindex(df.index,fill_value=0).max()),'binary_unchanged_by_same_customer_same_month_collapse':True,'delay_sensitivity_not_operational':sensitivity})
pd.concat(frames,ignore_index=True).to_csv(root/'preprocessed_asof_review.csv',index=False)
(root/'preprocessing_review_results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps(out,indent=2,ensure_ascii=False))
