"""Verify saved stage-7 arrays and refresh report wording; no model training."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import prepare_and_eda as prep

root = Path(__file__).resolve().parent
frame = pd.read_csv(root/'prepared/snapshots_features_and_membership.csv.gz', dtype={'Customer_ID':str},
                    parse_dates=['prediction_date','outcome_window_start','outcome_window_end'])
manifest = json.loads((root/'run_manifest.json').read_text(encoding='utf-8'))
summary = pd.read_csv(root/'split_summary.csv')
audit = json.loads((root/'audit/source_quality.json').read_text(encoding='utf-8'))
findings = json.loads((root/'eda/train_findings.json').read_text(encoding='utf-8'))
dictionary = pd.read_csv(root/'feature_dictionary_and_decisions.csv')
features = dictionary.feature.tolist()
dictionary = prep.build_dictionary(features, manifest['log1p_columns'], manifest['included_train_constants_removed'])
prep.csv(dictionary, 'feature_dictionary_and_decisions.csv')
checks = pd.read_csv(root/'audit/verification_checks.csv').fillna('').to_dict('records')
more = []

def check(name, ok, detail=''):
    assert ok, name
    more.append({'check':name, 'passed':bool(ok), 'detail':detail})

excluded = set(pd.read_csv(root/'audit/training_known_repeated_complaint_ids.csv', dtype=str).Customer_ID)
for scenario in ['included','excluded_training_known']:
    folder = root/'prepared'/scenario
    params = json.loads((folder/'preprocessing_parameters.json').read_text(encoding='utf-8'))
    subset = frame if scenario=='included' else frame[~frame.Customer_ID.isin(excluded)]
    keep = params['features_before_indicators']
    train = subset[subset.split.eq('train')]
    t = train[keep].copy()
    for col in params['log1p_columns']:
        t[col] = np.log1p(t[col])
    check(scenario+' imputation medians reproducible from training only',
          np.allclose(t.median().to_numpy(), pd.Series(params['transformed_space_medians']).reindex(keep).to_numpy()))
    for split in ['train','validation','test']:
        data = subset[subset.split.eq(split)]
        x = data[keep].copy()
        for col in params['log1p_columns']:
            x[col] = np.log1p(x[col])
        x = x.fillna(params['transformed_space_medians'])
        for col in params['missing_indicator_columns']:
            x[col+'__missing'] = data[col].isna().astype(int)
        tree = np.load(folder/f'X_{split}_tree.npz')
        lr = np.load(folder/f'X_{split}_LR.npz')
        check(scenario+' '+split+' saved tree array matches raw X and frozen parameters',
              np.allclose(x.to_numpy(), tree['X'], atol=1e-8))
        expected_lr = (x-pd.Series(params['LR_mean']))/pd.Series(params['LR_scale_ddof0'])
        check(scenario+' '+split+' saved LR array matches frozen training standardization',
              np.allclose(expected_lr.to_numpy(), lr['X'], atol=1e-8))
        meta = pd.read_csv(folder/f'rows_{split}.csv.gz',dtype={'Customer_ID':str})
        check(scenario+' '+split+' row alignment and finite arrays',
              meta.Customer_ID.tolist()==data.Customer_ID.tolist() and np.isfinite(tree['X']).all()
              and np.isfinite(lr['X']).all() and tree['X'].shape[1]==37)
        if split=='train':
            check(scenario+' LR train mean zero and std one',
                  np.allclose(lr['X'].mean(axis=0),0,atol=1e-8)
                  and np.allclose(lr['X'].std(axis=0),1,atol=1e-8))
            totals = meta.groupby('Customer_ID').sample_weight.sum()
            check(scenario+' customer total weights equal and mean row weight one',
                  np.allclose(totals.to_numpy(),len(meta)/meta.Customer_ID.nunique())
                  and np.isclose(meta.sample_weight.mean(),1))

# Update correlation effective sample sizes without redoing any analysis or touching val/test y.
train = frame[frame.split.eq('train')].copy()
for subset, data in [('all',train),('quiet',train[train.has_record_before_cutoff.eq(0)])]:
    path = root/f'eda/train_{subset}_target_relationships.csv'
    result = pd.read_csv(path)
    result['paired_nonmissing_rows'] = result.feature.map(data[features].notna().sum())
    prep.csv(result, f'eda/train_{subset}_target_relationships.csv')
    findings[subset]['top_target_relationships'] = result.head(8).to_dict('records')
    assert not result.head(8).isna().any().any()

removed = [
    ('Customer_ID','exclude from X; retain for linkage and grouped weighting','Identifier has no behavioral meaning'),
    ('Date / prediction_date','exclude raw date from X; derive past windows and elapsed days','Keep consistent as-of feature construction'),
    ('Customer_Tier','exclude','Historical validity metadata unavailable; a constant customer attribute is not proof of as-of validity'),
    ('Customer_Segment','exclude','Historical validity metadata unavailable'),
    ('Category','replace raw category with past-180-day shares and category count','Retain historical composition at customer-cutoff grain'),
    ('Purchase_Channel','replace raw category with past-180-day Digital row share','Retain historical usage at customer-cutoff grain'),
    ('Revenues','replace raw transaction value with historical sums and changes','Match customer-cutoff grain'),
    ('Complaints / complaint_record_date','replace with has_record_before_cutoff','All complaint values are 1; counts and timing semantics are uncertain'),
    ('future transactions / churn event date / reentry','exclude from X; use only for outcome construction or audit','Unavailable at prediction time; prevent label leakage'),
    ('split / outcome_window_start / outcome_window_end / template flag','exclude from X; retain as metadata','Split administration and sensitivity analysis metadata'),
]
prep.csv(pd.DataFrame(removed,columns=['source_column_or_group','decision','reason']), 'excluded_columns_and_reasons.csv')
code = ast.parse((root/'prepare_and_eda.py').read_text(encoding='utf-8'))
calls = [node.func.attr for node in ast.walk(code) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)]
check('No predictive fit, prediction or tuning call in preparation program',
      not set(calls)&{'fit','fit_predict','predict','predict_proba','partial_fit','fit_transform'})
checks += more
manifest['verification_checks_passed'] = len(checks)
manifest['preparation_script_sha256'] = hashlib.sha256((root/'prepare_and_eda.py').read_bytes()).hexdigest()
prep.csv(pd.DataFrame(checks), 'audit/verification_checks.csv')
prep.save_json(root/'run_manifest.json',manifest)
prep.save_json(root/'eda/train_findings.json',findings)
prep.write_report(audit,summary,findings,dictionary,checks,manifest)
print(json.dumps({'checks_passed':len(checks),'additional_saved_array_checks':len(more),'models_trained':0,
                  'candidate_features':31,'prepared_features':37,'report':str(root/'분석결과_1-7단계.html')},ensure_ascii=False))
