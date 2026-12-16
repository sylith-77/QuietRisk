"""Reproducible inspection; does not train a model or modify source CSVs."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
p = pd.read_csv(ROOT / 'beer_purchases.csv')
c = pd.read_csv(ROOT / 'customer_complaints.csv')
hashes = {}
for name, expected in [('beer_purchases.csv', '0285f20c0e8310379baf31447aa5d91cecded840'), ('customer_complaints.csv', '2022f80ce28ee13b1a8631ed93864d311038e78f')]:
    data = (ROOT / name).read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    hashes[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'git_blob_sha1': blob, 'matches_github': blob == expected}

summary = {'hashes': hashes, 'source_commit_for_beer_files': '76879eb7e792ea03525b40c1ad242c5ddb50fdda'}
for label, df in [('purchases', p), ('complaints', c)]:
    summary[label] = {'rows': len(df), 'columns': list(df.columns), 'missing': df.isna().sum().to_dict(), 'duplicate_rows': int(df.duplicated().sum()), 'unique_customers': int(df.Customer_ID.nunique())}
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y', errors='raise')
    df['Customer_ID'] = df.Customer_ID.astype('int64')
    summary[label].update(date_min=str(df.Date.min().date()), date_max=str(df.Date.max().date()))
ps, cs = set(p.Customer_ID), set(c.Customer_ID)
summary['id_linkage'] = {'purchase_customers_with_complaint': len(ps & cs), 'purchase_customers_without_complaint': len(ps - cs), 'complaint_customers_without_purchase': len(cs - ps)}
summary['complaint_values'] = c.Complaints.value_counts().to_dict()
signatures = c.groupby('Customer_ID').Date.agg(lambda x: tuple(sorted(x)))
long_signatures = signatures[signatures.map(len) >= 10]
repeated = long_signatures.value_counts()
largest = repeated.index[0]
summary['repeated_complaint_date_sets'] = {
    'customers_with_at_least_10_complaints': len(long_signatures),
    'unique_complete_date_sets': len(repeated),
    'customers_sharing_complete_date_set': int(repeated[repeated > 1].sum()),
    'largest_shared_group_customers': int(repeated.iloc[0]),
    'complaint_dates_per_customer_in_largest_group': len(largest),
    'interpretation': 'Identical full complaint date sets across different customer IDs; suggests templating, copying or processing. Does not prove synthetic origin.'
}
summary['customer_attributes_vary'] = {col: int((p.groupby('Customer_ID')[col].nunique() > 1).sum()) for col in ['Customer_Tier', 'Customer_Segment']}
first = p.groupby('Customer_ID').Date.min()
last = p.groupby('Customer_ID').Date.max()
linked = c[c.Customer_ID.isin(ps)].copy()
summary['complaint_timing'] = {'before_first_purchase_rows': int((linked.Date < linked.Customer_ID.map(first)).sum()), 'after_last_purchase_rows': int((linked.Date > linked.Customer_ID.map(last)).sum())}
gaps = p.sort_values(['Customer_ID', 'Date']).groupby('Customer_ID').Date.diff().dt.days
medians = gaps.groupby(p.sort_values(['Customer_ID', 'Date']).Customer_ID).median()
summary['median_interpurchase_days_quantiles'] = medians.quantile([.5, .9, .95, .99]).to_dict()

end = p.Date.max()
experiments = []
for horizon in [180, 365]:
    cutoff = end - pd.Timedelta(days=horizon)
    history = p[p.Date <= cutoff]
    future_ids = set(p[(p.Date > cutoff) & (p.Date <= end)].Customer_ID)
    complaint_prior_ids = set(c[c.Date <= cutoff].Customer_ID)
    for active_only in [False, True]:
        cohort = set(history.Customer_ID)
        if active_only:
            cohort &= set(history[history.Date > cutoff - pd.Timedelta(days=365)].Customer_ID)
        quiet = cohort - complaint_prior_ids
        quiet_churn = quiet - future_ids
        experiments.append({'horizon_days': horizon, 'cutoff': str(cutoff.date()), 'outcome_end': str(end.date()), 'cohort': 'purchased_in_prior_365_days' if active_only else 'all_historical_purchasers', 'customers': len(cohort), 'no_prior_complaint': len(quiet), 'no_prior_complaint_and_no_future_purchase': len(quiet_churn), 'quiet_inactivity_rate': len(quiet_churn)/len(quiet) if quiet else None, 'quiet_no_future_purchase_and_no_complaint_through_end': len(quiet_churn - set(c[c.Date <= end].Customer_ID))})
summary['cohort_checks'] = experiments
(ROOT / 'audit_results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(summary, indent=2, ensure_ascii=False))
