"""Independent raw-string forensic check: no pandas, date parsing or table joins."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
complaints = defaultdict(list)
raw_rows = []
with (root / 'customer_complaints.csv').open(newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        complaints[row['Customer_ID']].append(row['Date'])
        raw_rows.append((row['Customer_ID'], row['Date'], row['Complaints']))
by_signature = defaultdict(list)
for cid, dates in complaints.items():
    if len(dates) >= 10:
        by_signature[tuple(sorted(dates))].append(cid)
groups = sorted(by_signature.items(), key=lambda x: -len(x[1]))
dates, ids = groups[0]
id_set = set(ids)
purchase_rows = defaultdict(list)
with (root / 'beer_purchases.csv').open(newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        cid = row['Customer_ID']
        # The source uses integral IDs printed with '.0'; removal is exact string editing.
        normalized = cid[:-2] if cid.endswith('.0') else cid
        if normalized in id_set:
            purchase_rows[normalized].append(tuple(row[k] for k in row if k != 'Customer_ID'))
sequence_groups = Counter(tuple(complaints[cid]) for cid in ids)
purchase_signatures = Counter(tuple(sorted(rows)) for rows in purchase_rows.values())
out = {
    'method': 'csv.DictReader; raw customer IDs and raw date strings; no date parser, pandas, joins or random generation',
    'rows': len(raw_rows),
    'customers_at_least_10': sum(len(x) >= 10 for x in complaints.values()),
    'customers_in_repeated_raw_date_lists': sum(len(v) for v in by_signature.values() if len(v) > 1),
    'largest_group': {
        'customers': len(ids), 'dates_per_customer': len(dates),
        'unique_dates_per_customer': len(set(dates)),
        'unique_original_row_order_sequences': len(sequence_groups),
        'customer_ids_first_10': ids[:10], 'raw_dates_first_10_sorted_lexically': list(dates[:10]),
        'purchase_customers_present': len(purchase_rows),
        'distinct_complete_purchase_histories': len(purchase_signatures),
        'purchase_row_counts': dict(Counter(len(x) for x in purchase_rows.values())),
    },
    'top_10_groups': [{'customers': len(v), 'dates_per_customer': len(k)} for k,v in groups[:10]],
    'initial_upload_provenance': {
        'commit': '538bd9f7891e423caced4293f97bb3f8a3381130',
        'uploaded_at_utc': '2025-02-08T11:57:23Z',
        'original_path': 'Customer Complaints.csv',
        'initial_git_blob_sha1': '2022f80ce28ee13b1a8631ed93864d311038e78f',
        'current_git_blob_sha1': '2022f80ce28ee13b1a8631ed93864d311038e78f',
        'initial_and_current_identical': True,
        'source': 'https://github.com/Datakortex/Datasets/tree/538bd9f7891e423caced4293f97bb3f8a3381130'
    },
    'interpretation': {
        'established': ['Repetition is present in raw strings before parsing or joining.', 'Identical complaint histories do not mean identical purchase histories.'],
        'not_established': ['How the author created these records.', 'Whether records are synthetic, transformed, copied or expanded by an upstream join.', 'Which customer, if any, is the true owner of a repeated complaint history.']
    }
}
previous = json.loads((root / 'audit_results.json').read_text(encoding='utf-8'))
assert out['customers_at_least_10'] == previous['repeated_complaint_date_sets']['customers_with_at_least_10_complaints']
assert out['customers_in_repeated_raw_date_lists'] == previous['repeated_complaint_date_sets']['customers_sharing_complete_date_set']
assert len(ids) == previous['repeated_complaint_date_sets']['largest_shared_group_customers']
(root / 'largest_group_raw_complaints.csv').write_text('Customer_ID,Date,Complaints\n' + ''.join(f'{cid},{date},{value}\n' for cid,date,value in raw_rows if cid in id_set), encoding='utf-8')
(root / 'forensics_results.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(out, indent=2, ensure_ascii=False))
