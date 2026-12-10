"""Approved stages 1-7 only. No estimators, predictions, tuning or test-target EDA.

Run using the existing workspace Python (bundled runtime lacks plotting).
All fitted quantities below are preprocessing statistics, never predictive models.
"""
from pathlib import Path
import hashlib
import html
import json
import platform
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent.parent / 'beer_data_audit'
PROPOSAL = ROOT.parent / 'split_proposal'
for folder in ['audit', 'eda', 'prepared', 'figures']:
    (ROOT / folder).mkdir(exist_ok=True)
font = Path('C:/Windows/Fonts/malgun.ttf')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams['axes.unicode_minus'] = False


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str,
                               allow_nan=False), encoding='utf-8')


def csv(df, name, index=False):
    df.to_csv(ROOT / name, index=index, encoding='utf-8-sig')


def read_sources():
    p = pd.read_csv(SOURCE / 'beer_purchases.csv', dtype={'Customer_ID': str})
    c = pd.read_csv(SOURCE / 'customer_complaints.csv', dtype={'Customer_ID': str})
    audit = {}
    for name, frame, money in [('purchase', p, 'Revenues'), ('complaint', c, 'Complaints')]:
        dates = pd.to_datetime(frame.Date, format='%m/%d/%Y', errors='coerce')
        schema = pd.DataFrame({'column': frame.columns,
                              'dtype': [str(frame[x].dtype) for x in frame],
                              'missing': [int(frame[x].isna().sum()) for x in frame],
                              'unique_values': [int(frame[x].nunique()) for x in frame]})
        csv(schema, f'audit/{name}_schema.csv')
        audit[name] = {'rows': len(frame), 'unique_customers': int(frame.Customer_ID.nunique()),
                       'missing_cells': int(frame.isna().sum().sum()),
                       'invalid_dates': int(dates.isna().sum()),
                       'full_duplicate_rows_beyond_first': int(frame.duplicated().sum()),
                       'date_min': str(dates.min().date()), 'date_max': str(dates.max().date()),
                       'numeric_min': float(frame[money].min()),
                       'numeric_max': float(frame[money].max()),
                       'zero_numeric': int(frame[money].eq(0).sum()),
                       'negative_numeric': int(frame[money].lt(0).sum())}
        assert dates.notna().all() and frame.Customer_ID.notna().all()
    bad = ~p.Customer_ID.str.fullmatch(r'\d+')
    csv(p.loc[bad], 'audit/quarantined_purchase_ids.csv')
    assert int(bad.sum()) == 54
    p = p.loc[~bad].copy()
    p['date'] = pd.to_datetime(p.Date, format='%m/%d/%Y')
    c['record_date'] = pd.to_datetime(c.Date, format='%m/%d/%Y')
    assert c.Customer_ID.str.fullmatch(r'\d+').all()
    assert p.Revenues.gt(0).all() and c.Complaints.eq(1).all()
    # Equal rows may represent distinct purchases: retain their spend contribution.
    csv(p[p.duplicated(list(p.columns[:-1]), keep=False)], 'audit/purchase_duplicate_review.csv')
    attrs = p.groupby('Customer_ID')[['Customer_Tier', 'Customer_Segment']].nunique()
    audit['attribute_history'] = {'tier_customers_with_multiple_values': int(attrs.Customer_Tier.gt(1).sum()),
                                 'segment_customers_with_multiple_values': int(attrs.Customer_Segment.gt(1).sum()),
                                 'decision': 'Exclude both attributes: no historical validity metadata; constant customer values do not prove as-of availability.'}
    pid, cid = set(p.Customer_ID), set(c.Customer_ID)
    audit['linkage'] = {'purchase_rows_after_quarantine': len(p), 'purchase_customers': len(pid),
                        'purchase_customers_with_any_record_full_history': len(pid & cid),
                        'purchase_customers_without_any_record_full_history': len(pid - cid),
                        'complaint_customers_without_purchase': len(cid - pid)}
    audit['source_sha256'] = {n: hashlib.sha256((SOURCE / n).read_bytes()).hexdigest()
                              for n in ['beer_purchases.csv', 'customer_complaints.csv']}
    return p, c, audit


def repeated_ids(c, cutoff):
    history = c[(c.record_date <= cutoff) & c.Complaints.gt(0)]
    signatures = history.groupby('Customer_ID').record_date.agg(lambda s: tuple(sorted(s)))
    eligible = signatures[signatures.map(len) >= 10]
    counts = eligible.value_counts()
    shared = set(counts[counts > 1].index)
    ids = {cid for cid, sig in eligible.items() if sig in shared}
    return ids


def features_asof(p, c, t):
    h = p[p.date <= t]
    days = h[['Customer_ID', 'date']].drop_duplicates().sort_values(['Customer_ID', 'date'])
    last = days.groupby('Customer_ID').date.max()
    ids = last[(t - last).dt.days < 180].index.sort_values()
    x = pd.DataFrame(index=ids)
    x['recency_days'] = (t - last.reindex(ids)).dt.days
    x['tenure_days'] = (t - days.groupby('Customer_ID').date.min().reindex(ids)).dt.days
    x['lifetime_purchase_days'] = days.groupby('Customer_ID').size().reindex(ids)
    x['lifetime_spend'] = h.groupby('Customer_ID').Revenues.sum().reindex(ids)
    gaps = days.assign(gap=days.groupby('Customer_ID').date.diff().dt.days)
    for stat in ['median', 'mean', 'std']:
        x[f'gap_{stat}'] = getattr(gaps.groupby('Customer_ID').gap, stat)().reindex(ids)
    x['gap_available'] = x.gap_median.notna().astype(int)
    x['recency_to_median_gap'] = x.recency_days / x.gap_median.replace(0, np.nan)
    for window in [30, 90, 180, 365]:
        lower = t - pd.Timedelta(days=window)
        recent = h[h.date > lower]
        recent_days = days[days.date > lower]
        x[f'purchase_days_{window}'] = recent_days.groupby('Customer_ID').size().reindex(ids, fill_value=0)
        x[f'spend_{window}'] = recent.groupby('Customer_ID').Revenues.sum().reindex(ids, fill_value=0)
    lower, upper = t - pd.Timedelta(days=180), t - pd.Timedelta(days=90)
    dprev = days[(days.date > lower) & (days.date <= upper)]
    prev = h[(h.date > lower) & (h.date <= upper)]
    x['purchase_days_previous90'] = dprev.groupby('Customer_ID').size().reindex(ids, fill_value=0)
    x['spend_previous90'] = prev.groupby('Customer_ID').Revenues.sum().reindex(ids, fill_value=0)
    for prefix, now, before in [('frequency', 'purchase_days_90', 'purchase_days_previous90'),
                                ('spend', 'spend_90', 'spend_previous90')]:
        x[f'{prefix}_change90'] = x[now] - x[before]
        x[f'{prefix}_ratio90'] = x[now] / x[before].replace(0, np.nan)
        x[f'{prefix}_previous90_zero'] = x[before].eq(0).astype(int)
    recent = h[h.date > lower]
    for cat in ['Beer', 'Snacks', 'Accessories']:
        amount = recent[recent.Category == cat].groupby('Customer_ID').Revenues.sum().reindex(ids, fill_value=0)
        x[f'category_share180_{cat}'] = amount / x.spend_180.replace(0, np.nan)
    x['category_count180'] = recent.groupby('Customer_ID').Category.nunique().reindex(ids, fill_value=0)
    total = recent.groupby('Customer_ID').size().reindex(ids)
    digital = recent[recent.Purchase_Channel == 'Digital'].groupby('Customer_ID').size().reindex(ids, fill_value=0)
    x['digital_row_share180'] = digital / total
    x['has_record_before_cutoff'] = x.index.isin(set(c[(c.record_date <= t) & c.Complaints.gt(0)].Customer_ID)).astype(int)
    x.index.name = 'Customer_ID'
    return x.reset_index()


def make_labels(p, ids, t):
    # Only the spell in progress at T can reach 180 days within (T,T+180].
    # A spell beginning after T cannot reach 180 until after T+180.
    days = p[['Customer_ID', 'date']].drop_duplicates()
    last = days[days.date <= t].groupby('Customer_ID').date.max().reindex(ids)
    nxt = days[days.date > t].groupby('Customer_ID').date.min().reindex(ids)
    event = last + pd.Timedelta(days=180)
    # Purchase on the threshold day interrupts the spell (strict gap >180).
    y = (nxt.isna() | nxt.gt(event)).astype('int8')
    assert event.gt(t).all() and event.le(t + pd.Timedelta(days=180)).all()
    return pd.DataFrame({'target_churn_180': y.to_numpy(),
                         'event_date_if_churn': event.where(y.eq(1)).to_numpy()}, index=ids)


def build_dictionary(features, logcols, constant):
    rows = []
    formulas = {'recency_days': 'T - latest purchase day <=T',
                'tenure_days': 'T - first observed purchase day <=T',
                'gap_median': 'median of distinct historical purchase-day gaps',
                'gap_mean': 'mean of distinct historical purchase-day gaps',
                'gap_std': 'sample std of historical purchase-day gaps (ddof=1)',
                'gap_available': '1 if >=2 distinct past purchase days else 0',
                'recency_to_median_gap': 'recency_days / gap_median; missing when unavailable',
                'frequency_change90': 'purchase_days_90 - purchase_days_previous90',
                'spend_change90': 'spend_90 - spend_previous90',
                'frequency_ratio90': 'purchase_days_90 / purchase_days_previous90; zero denominator -> missing',
                'spend_ratio90': 'spend_90 / spend_previous90; zero denominator -> missing',
                'category_count180': 'distinct product categories within (T-180,T]',
                'digital_row_share180': 'Digital rows / all purchase rows within (T-180,T]',
                'has_record_before_cutoff': '1 if any positive complaint record date <=T; not proof of receipt date'}
    for col in features:
        formula = formulas.get(col, 'sum Revenues or count distinct purchase days in the named past window')
        if col.startswith('category_share'):
            formula = f'{col.split("_")[-1]} revenue in (T-180,T] / spend_180'
        if col.endswith('previous90_zero'):
            formula = '1 if previous90 denominator is zero else 0'
        if col.startswith('lifetime_'):
            formula = 'total spend or distinct purchase days in all observed history <=T'
        if col == 'recency_days':
            reason = 'Rule baseline and time elapsed toward the operational 180-day event'
        elif col == 'tenure_days':
            reason = 'Distinguish short observed history from established purchase history; not actual customer tenure'
        elif col.startswith(('gap_', 'recency_to_')):
            reason = 'Distinguish usual purchase cadence, irregularity and delay relative to personal cadence'
        elif col.endswith('previous90_zero'):
            reason = 'Distinguish undefined activity ratios from an observed zero ratio; exact redundant flags recorded for stage 12 review'
        elif 'ratio90' in col or 'change90' in col:
            reason = 'Capture decline or growth relative to the preceding non-overlapping 90 days'
        elif col.startswith(('category_', 'digital_')):
            reason = 'Capture historical purchase composition and channel usage rather than unverifiable current customer attributes'
        elif col == 'has_record_before_cutoff':
            reason = 'Define observed no-record cohort and allow all-customer training; complaint timing semantics remain unverified'
        else:
            reason = 'Measure historical purchase activity at multiple time scales; spend tails handled with log1p, not deletion'
        if col in constant:
            decision = 'remove: constant in included training data'
        else:
            decision = 'keep for first-round model comparison; importance and ablation not yet assessed'
        rows.append({'feature': col, 'formula': formula,
                     'availability': 'purchase/complaint records <=T only',
                     'log1p': col in logcols, 'decision': decision, 'reason': reason})
    return pd.DataFrame(rows)


def prepare_matrices(frame, features, logcols, excluded):
    result = []
    parameters = {}
    for scenario, mask in [('included', pd.Series(True, index=frame.index)),
                            ('excluded_training_known', ~frame.Customer_ID.isin(excluded))]:
        sub = frame.loc[mask].copy()
        tr = sub[sub.split.eq('train')]
        # Constants determined on this scenario's train only, identical rule both scenarios.
        keep = [f for f in features if tr[f].nunique(dropna=False) > 1]
        misscols = [f for f in keep if tr[f].isna().any()]
        med = tr[keep].median()
        assert med.notna().all()
        transform_cols = [f for f in logcols if f in keep]

        def transform(data):
            x = data[keep].copy()
            for col in transform_cols:
                assert x[col].dropna().ge(0).all()
                x[col] = np.log1p(x[col])
            # log(median(x)) equals median(log(x)) except interpolation for an even n;
            # define medians explicitly in transformed space to match future pipeline.
            for col in keep:
                x[col] = x[col].fillna(medians[col])
            for col in misscols:
                x[col + '__missing'] = data[col].isna().astype(int)
            return x

        transformed_train = tr[keep].copy()
        for col in transform_cols:
            transformed_train[col] = np.log1p(transformed_train[col])
        medians = transformed_train.median().to_dict()
        xt = transform(tr)
        means = xt.mean()
        scales = xt.std(ddof=0).replace(0, 1)
        train_counts = tr.Customer_ID.value_counts()
        weights = 1 / tr.Customer_ID.map(train_counts)
        normalized = weights / weights.mean()
        params = {'features_before_indicators': keep, 'features_after_preprocessing': list(xt.columns),
                  'log1p_columns': transform_cols, 'missing_indicator_columns': misscols,
                  'transformed_space_medians': medians, 'LR_mean': means.to_dict(),
                  'LR_scale_ddof0': scales.to_dict(), 'categorical_encoding': 'none: no eligible raw categorical features retained',
                  'fit_scope': 'this scenario training split only; unweighted preprocessing statistics',
                  'training_weight': '(1 / number of training snapshots of customer), normalized to mean 1'}
        parameters[scenario] = params
        folder = ROOT / 'prepared' / scenario
        folder.mkdir(exist_ok=True)
        for split in ['train', 'validation', 'test']:
            data = sub[sub.split.eq(split)]
            tree = transform(data)
            lr = (tree - means) / scales
            assert np.isfinite(tree.to_numpy()).all() and np.isfinite(lr.to_numpy()).all()
            np.savez_compressed(folder / f'X_{split}_tree.npz', X=tree.to_numpy(dtype=np.float64),
                                feature_names=np.array(tree.columns, dtype=str))
            np.savez_compressed(folder / f'X_{split}_LR.npz', X=lr.to_numpy(dtype=np.float64),
                                feature_names=np.array(lr.columns, dtype=str))
            meta = data[['Customer_ID', 'prediction_date', 'has_record_before_cutoff',
                         'outcome_window_start', 'outcome_window_end']].copy()
            if split == 'train':
                meta['sample_weight'] = normalized.reindex(data.index)
                totals = meta.groupby('Customer_ID').sample_weight.sum()
                assert np.allclose(totals, totals.iloc[0])
            csv(meta, f'prepared/{scenario}/rows_{split}.csv.gz')
            # Store targets separately; do not print, summarize, plot or inspect val/test outcomes.
            csv(data[['target_churn_180']], f'prepared/{scenario}/y_{split}.csv.gz')
            result.append({'scenario': scenario, 'split': split, 'rows': len(data),
                           'unique_customers': int(data.Customer_ID.nunique()),
                           'quiet_rows': int(data.has_record_before_cutoff.eq(0).sum()),
                           'quiet_unique_customers': int(data.loc[data.has_record_before_cutoff.eq(0), 'Customer_ID'].nunique()),
                           'prepared_features': tree.shape[1], 'cutoffs': int(data.prediction_date.nunique()),
                           'first_cutoff': str(data.prediction_date.min().date()),
                           'last_cutoff': str(data.prediction_date.max().date()),
                           'earliest_outcome_start': str(data.outcome_window_start.min().date()),
                           'latest_outcome_end': str(data.outcome_window_end.max().date())})
        z = (xt - means) / scales
        csv(pd.DataFrame({'feature': xt.columns, 'train_mean_before_scaling': means,
                           'train_std_before_scaling': scales,
                           'train_mean_after_scaling': z.mean(),
                           'train_std_after_scaling': z.std(ddof=0)}),
            f'prepared/{scenario}/scaling_check.csv')
        save_json(folder / 'preprocessing_parameters.json', params)
    summary = pd.DataFrame(result)
    summary['fraction'] = summary.rows / summary.groupby('scenario').rows.transform('sum')
    csv(summary, 'split_summary.csv')
    return summary, parameters


def eda(frame, features, excluded):
    tr = frame[frame.split.eq('train')].copy()
    outputs = {}
    for name, mask in [('all', pd.Series(True, index=tr.index)),
                       ('quiet', tr.has_record_before_cutoff.eq(0))]:
        data = tr.loc[mask]
        numeric = data[features]
        desc = numeric.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
        desc['missing_n'] = numeric.isna().sum()
        desc['missing_fraction'] = numeric.isna().mean()
        desc['skew'] = numeric.skew()
        q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
        desc['outside_1_5_IQR_n'] = ((numeric.lt(q1 - 1.5 * (q3 - q1))) | (numeric.gt(q3 + 1.5 * (q3 - q1)))).sum()
        csv(desc.reset_index(names='feature'), f'eda/train_{name}_descriptive.csv')
        corr = {}
        for method in ['pearson', 'spearman']:
            corr[method] = numeric.corr(method=method)
            csv(corr[method].reset_index(names='feature'), f'eda/train_{name}_{method}.csv')
        target = pd.DataFrame({'feature': features,
                               'pearson_with_target': [data[f].corr(data.target_churn_180) if data[f].nunique()>1 else np.nan for f in features],
                               'spearman_with_target': [data[f].corr(data.target_churn_180, method='spearman') if data[f].nunique()>1 else np.nan for f in features]})
        target['paired_nonmissing_rows'] = [int(data[f].notna().sum()) for f in features]
        target['abs_spearman'] = target.spearman_with_target.abs()
        target = target.sort_values('abs_spearman', ascending=False)
        csv(target, f'eda/train_{name}_target_relationships.csv')
        group_stats = data.groupby('target_churn_180')[features].agg(['count', 'mean', 'median'])
        csv(group_stats, f'eda/train_{name}_by_target.csv', index=True)
        outputs[name] = {'rows': len(data), 'unique_customers': int(data.Customer_ID.nunique()),
                          'events': int(data.target_churn_180.sum()),
                          'event_rate': float(data.target_churn_180.mean()),
                          'top_target_relationships': target.head(8).fillna(0).to_dict('records')}
    temporal = tr.groupby('prediction_date').agg(rows=('Customer_ID', 'size'),
                                                 events=('target_churn_180', 'sum'),
                                                 event_rate=('target_churn_180', 'mean'),
                                                 mean_recency=('recency_days', 'mean'),
                                                 median_spend90=('spend_90', 'median'))
    qt = tr[tr.has_record_before_cutoff.eq(0)].groupby('prediction_date').agg(
        quiet_rows=('Customer_ID', 'size'), quiet_event_rate=('target_churn_180', 'mean'))
    temporal = temporal.join(qt)
    csv(temporal.reset_index(), 'eda/train_by_cutoff.csv')
    cross = tr.groupby('has_record_before_cutoff').agg(rows=('Customer_ID', 'size'),
                                                        events=('target_churn_180', 'sum'),
                                                        event_rate=('target_churn_180', 'mean'))
    csv(cross.reset_index(), 'eda/train_complaint_crosstab.csv')
    weights = 1 / tr.Customer_ID.map(tr.Customer_ID.value_counts())
    outputs['customer_balanced_event_rate'] = float(np.average(tr.target_churn_180, weights=weights))
    quiet = tr.has_record_before_cutoff.eq(0)
    outputs['customer_balanced_quiet_event_rate'] = float(np.average(tr.loc[quiet, 'target_churn_180'], weights=weights[quiet]))
    bins = []
    for subset, data in [('all', tr), ('quiet', tr[quiet])]:
        for f in ['recency_days', 'recency_to_median_gap', 'purchase_days_90', 'spend_90',
                  'frequency_change90', 'frequency_ratio90', 'gap_median']:
            good = data[f].notna()
            groups = pd.qcut(data.loc[good, f], q=5, duplicates='drop')
            temp = data.loc[good].groupby(groups, observed=True).agg(
                rows=('Customer_ID', 'size'), unique_customers=('Customer_ID', 'nunique'),
                events=('target_churn_180', 'sum'), event_rate=('target_churn_180', 'mean'))
            temp = temp.reset_index(names='bin')
            temp['bin'] = temp.bin.astype(str)
            temp['subset'], temp['feature'] = subset, f
            bins.append(temp)
    binned = pd.concat(bins, ignore_index=True)
    csv(binned, 'eda/train_binned_event_rates.csv')
    # Source categorical EDA is explicitly limited to purchases <= last training cutoff.
    # These are historical purchase categories/channels, not as-of snapshots of tier/segment.
    p = pd.read_csv(SOURCE / 'beer_purchases.csv', dtype={'Customer_ID': str})
    p['date'] = pd.to_datetime(p.Date, format='%m/%d/%Y')
    p = p[p.Customer_ID.str.fullmatch(r'\d+') & p.date.le(tr.prediction_date.max())]
    cats = pd.concat([p[col].value_counts(dropna=False).rename_axis('value').reset_index(name='rows').assign(column=col)
                      for col in ['Category', 'Purchase_Channel', 'Customer_Tier', 'Customer_Segment']])
    csv(cats, 'eda/train_source_category_counts.csv')
    highly = []
    co = tr[features].corr(method='spearman')
    for i, a in enumerate(features):
        for b in features[i+1:]:
            v = co.loc[a, b]
            if pd.notna(v) and abs(v) >= .95:
                highly.append({'feature_a': a, 'feature_b': b, 'spearman': v,
                               'decision': 'retain pending model ablation; no automatic correlation-based removal'})
    csv(pd.DataFrame(highly, columns=['feature_a', 'feature_b', 'spearman', 'decision']), 'eda/high_correlation_pairs.csv')
    outputs['high_correlation_pairs_ge_095'] = len(highly)
    outputs['event_rates_descriptive_only'] = 'Snapshot rates, not unique-customer lifetime churn probabilities; no significance test treating rows as independent.'
    outputs['train_period_event_rate_range'] = [float(temporal.event_rate.min()), float(temporal.event_rate.max())]
    outputs['train_period_quiet_event_rate_range'] = [float(temporal.quiet_event_rate.min()), float(temporal.quiet_event_rate.max())]
    # Interactions, train only. Fixed bins are descriptive, never model thresholds.
    tr['recency_band'] = pd.cut(tr.recency_days, [-1, 30, 60, 90, 120, 150, 180])
    tr['cadence_band'] = pd.cut(tr.gap_median, [0, 30, 60, 90, 180, np.inf])
    interaction = tr[quiet].groupby(['recency_band', 'cadence_band'], observed=True).agg(
        rows=('Customer_ID', 'size'), events=('target_churn_180', 'sum'), event_rate=('target_churn_180', 'mean'))
    csv(interaction.reset_index(), 'eda/train_quiet_recency_cadence.csv')
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, f in zip(axes.flat, ['recency_days', 'gap_median', 'spend_90', 'purchase_days_90',
                                'frequency_ratio90', 'recency_to_median_gap']):
        values = tr[f].dropna()
        if f == 'spend_90':
            values = np.log1p(values)
        ax.hist(values, bins=40, color='#2f6b8a')
        ax.set_title(f + (' (log1p)' if f == 'spend_90' else ''), fontsize=10)
        ax.set_ylabel('고객 × 기준일 건수')
    fig.suptitle('학습 구간 피처 분포 — 원자료 극단값 유지')
    fig.tight_layout()
    fig.savefig(ROOT / 'figures/train_distributions.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(temporal.index, temporal.event_rate, marker='o', label='전체 고객')
    ax.plot(temporal.index, temporal.quiet_event_rate, marker='s', label='불만 기록 없는 고객')
    ax.set(ylabel='180일 이탈 사건 비율', title='학습 기준일별 이탈률 — 동일 고객 반복 포함')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(ROOT / 'figures/train_time_event_rates.png', dpi=150)
    plt.close(fig)
    selected = ['recency_days', 'tenure_days', 'gap_median', 'gap_std', 'recency_to_median_gap',
                'purchase_days_90', 'purchase_days_180', 'spend_90', 'spend_180',
                'frequency_change90', 'frequency_ratio90', 'category_count180', 'digital_row_share180']
    fig, ax = plt.subplots(figsize=(11, 9))
    mat = tr[selected].corr(method='spearman')
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap='RdBu_r')
    for row in range(len(selected)):
        for col in range(len(selected)):
            value = mat.iloc[row, col]
            label = f'{value:.2f}'.rstrip('0').rstrip('.') if pd.notna(value) else 'NA'
            if label == '-0':
                label = '0'
            ax.text(col, row, label, ha='center', va='center', fontsize=8,
                    color='white' if pd.notna(value) and abs(value) >= .6 else '#172b3a')
    ax.set_xticks(range(len(selected)), selected, rotation=70, ha='right', fontsize=8)
    ax.set_yticks(range(len(selected)), selected, fontsize=8)
    ax.set_title('학습 구간 주요 변수 Spearman 상관관계')
    fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout()
    fig.savefig(ROOT / 'figures/train_correlation.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, f in zip(axes, ['recency_days', 'recency_to_median_gap', 'frequency_change90']):
        b = binned[(binned.subset == 'quiet') & (binned.feature == f)]
        ax.bar(range(len(b)), b.event_rate, color='#2f6b8a')
        ax.set_xticks(range(len(b)), b.bin, rotation=35, ha='right', fontsize=8)
        ax.set_title(f, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_ylabel('이탈 사건 비율')
    fig.suptitle('학습 구간 무불만 고객: 변수 구간별 이탈률')
    fig.tight_layout()
    fig.savefig(ROOT / 'figures/train_quiet_relationships.png', dpi=150)
    plt.close(fig)
    return outputs


def checks(frame, p, c, features, proposal, summary, excluded):
    checks = []
    def record(name, ok, detail=''):
        assert ok, name
        checks.append({'check': name, 'passed': bool(ok), 'detail': detail})
    record('Source hashes match approved split proposal',
           all(hashlib.sha256((SOURCE / n).read_bytes()).hexdigest() == h for n, h in proposal['source_sha256'].items()))
    record('No duplicate customer-cutoff keys', not frame.duplicated(['Customer_ID', 'prediction_date']).any())
    membership = pd.read_csv(PROPOSAL / 'proposed_membership_no_outcomes.csv', dtype={'Customer_ID': str})
    cols = ['Customer_ID', 'prediction_date', 'split', 'has_record_before_cutoff', 'excluded_by_training_known_template']
    actual = frame[cols].copy()
    actual.prediction_date = actual.prediction_date.dt.strftime('%Y-%m-%d')
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), membership[cols].reset_index(drop=True), check_dtype=False)
    record('Membership and quiet status exactly match approved proposal', True)
    for a, b in [('train', 'validation'), ('validation', 'test')]:
        record(f'{a} outcomes mature before {b} starts',
               frame.loc[frame.split.eq(a), 'outcome_window_end'].max() < frame.loc[frame.split.eq(b), 'prediction_date'].min())
    record('Final follow-up observable', frame.outcome_window_end.max() <= p.date.max())
    record('Template IDs frozen using training-period records', len(excluded) == 4034)
    # Verify at three boundaries that future-source truncation changes no feature.
    for date in [proposal['cutoffs']['train_dates'][-1], proposal['cutoffs']['validation_dates'][0], proposal['cutoffs']['test_dates'][-1]]:
        t = pd.Timestamp(date)
        expected = features_asof(p, c, t)
        truncated = features_asof(p[p.date.le(t)], c[c.record_date.le(t)], t)
        pd.testing.assert_frame_equal(expected, truncated)
        record(f'Future-record removal leaves features invariant at {date}', True)
    # Independent label implementation: construct every actual 180-day gap event.
    d = p[['Customer_ID', 'date']].drop_duplicates().sort_values(['Customer_ID', 'date'])
    d['next'] = d.groupby('Customer_ID').date.shift(-1)
    d['event'] = d.date + pd.Timedelta(days=180)
    ev = d[(d.next.isna() | d.next.gt(d.event)) & d.event.le(p.date.max())]
    # Audit labels on training rows only; val/test target summaries remain closed.
    for t, data in frame[frame.split.eq('train')].groupby('prediction_date'):
        ids = set(ev.loc[ev.event.gt(t) & ev.event.le(t + pd.Timedelta(days=180)), 'Customer_ID'])
        alternative = data.Customer_ID.isin(ids).astype(int)
        record(f'Training labels match independent gap-event construction {t.date()}',
               np.array_equal(alternative.to_numpy(), data.target_churn_180.to_numpy()))
    # Boundary convention checks without a trained model.
    t = pd.Timestamp('2022-01-01')
    toy = pd.DataFrame({'Customer_ID': ['A','A','B','B','C','D','D'],
                        'date': [t-pd.Timedelta(days=100), t+pd.Timedelta(days=80),
                                 t-pd.Timedelta(days=100), t+pd.Timedelta(days=81),
                                 t-pd.Timedelta(days=179), t, t+pd.Timedelta(days=180)]})
    y = make_labels(toy, pd.Index(['A','B','C','D']), t).target_churn_180.tolist()
    record('180-day boundary / later return label checks', y == [0,1,1,0],
           'Purchase exactly at last+180 interrupts spell; later return preserves event.')
    csv(pd.DataFrame(checks), 'audit/verification_checks.csv')
    return checks


def write_report(audit, summary, findings, dictionary, checks, manifest):
    def table(df):
        return df.to_html(index=False, border=0, classes='data', float_format=lambda v: f'{v:,.4f}')
    inc = summary[summary.scenario.eq('included')].copy()
    inc['fraction'] = (inc.fraction * 100).map(lambda v: f'{v:.2f}%')
    title = '맥주 데이터 1~7단계 실행 결과'
    train_desc = pd.read_csv(ROOT / 'eda/train_all_descriptive.csv')
    missing = train_desc[train_desc.missing_n.gt(0)][['feature','missing_n','missing_fraction']]
    relationships = pd.read_csv(ROOT / 'eda/train_quiet_target_relationships.csv').head(10)
    limits = ['원본의 실제 수집 여부와 불만 Date의 접수일·처리일 의미는 미확인이다.',
              '불만 기록 없음은 실제 불만 제기 없음과 같다고 확인되지 않았다.',
              '구매 자료 시작 전 이력과 종료 후 거래는 관측되지 않는다. 180일 연속 미구매는 운영상 이탈 정의이다.',
              '같은 고객이 월별·구간별로 반복 등장한다. 행 수를 독립 고객 수로 해석하지 않는다.',
              '반복 불만 고객 제외는 학습 마지막 기준일까지 알 수 있는 정보를 사용한 민감도 분석이다. 초기 학습 기준일에 이미 알았던 고객 목록이라고 해석하지 않는다.',
              '검증·테스트 정답은 파일로 분리했지만 이 보고서의 타겟 EDA·선정에는 사용하지 않았다.',
              '2024-02-08은 이전 실험에서 확인한 테스트와 겹친다. 완전히 새 독립 검증이라고 주장할 수 없다.']
    sections = [f'<h1>{title}</h1><p>승인한 월별 시간순 분할과 고객별 가중치를 적용했다. 예측 모델 학습·성능 평가·튜닝은 실행하지 않았다.</p>',
        '<h2>1. 원본 데이터와 품질</h2>',
        table(pd.DataFrame([{'source':k, **v} for k,v in audit.items() if k in ['purchase','complaint']])),
        '<p>손상된 구매 ID 54행 격리 후 188,629행을 사용했다. 완전 중복 구매 3행은 거래 식별자가 없어 유지했다. 구매일 수는 같은 날을 한 번만 세며 금액은 원본 행 합계를 사용한다. 음수·0 매출은 없다. 모든 불만 행의 Complaints는 1이다.</p>',
        '<h2>2. EDA — 학습 구간만</h2>',
        table(pd.DataFrame([{'subset':k, **{a:b for a,b in findings[k].items() if a != 'top_target_relationships'}} for k in ['all','quiet']])),
        '<p>이탈률은 고객 × 기준일의 사건 비율이다. 고유 고객의 생애 이탈률이 아니다. 고객 균등 가중 전체 이탈률은 '
        f'{findings["customer_balanced_event_rate"]:.2%}, 무불만 고객은 {findings["customer_balanced_quiet_event_rate"]:.2%}이다. 통계적 유의성 검정이나 독립 행 가정의 신뢰구간은 계산하지 않았다.</p>',
        '<img src="figures/train_distributions.png"><img src="figures/train_time_event_rates.png">',
        '<h2>3. 변수 관계·타겟 관계</h2>', table(relationships),
        f'<p>절대 Spearman 상관 0.95 이상 피처 쌍은 {findings["high_correlation_pairs_ge_095"]}개다. 관계가 높거나 낮다는 이유만으로 자동 제거하지 않았다. 계수는 피처 중요도·인과관계·모델 성능을 뜻하지 않는다. 비율 피처의 상관계수는 분모가 0인 행을 제외한 관측 쌍에서 계산하므로 최근성 등 전체 행의 계수와 표본이 다르다. 무불만 표본에서는 불만 기록 유무가 상수이므로 해당 상관계수는 정의되지 않는다.</p>',
        '<img src="figures/train_correlation.png"><img src="figures/train_quiet_relationships.png">',
        '<h2>4. 피처 제거와 보존</h2><p>고객 ID·기준일은 연결용으로 보관하고 입력에서 제외했다. 미래 거래·이탈 발생일·정답은 입력에서 제외했다. 불만 횟수·불만 간격은 날짜 의미와 반복 패턴 문제 때문에 제외했다. Customer_Tier·Customer_Segment는 고객별 단일값이지만 역사적 유효 시점을 확인할 수 없어 제외했다. 원본 Category·Purchase_Channel은 과거 180일 비중 등 수치 피처로 변환했다.</p>',
        '<h2>5. 전처리</h2><p>학습 구간에서 상수 제거, 구매금액·구매일 수 log1p, 변환 후 중앙값 대체, 학습에서 결측이 있는 변수의 결측 표시를 적용했다. LR 입력만 학습 평균·모집단 표준편차로 표준화했다. 트리 입력은 같은 결측 처리·log1p를 사용하고 표준화하지 않았다. 이상치는 자동 절단하지 않았다. 남은 원본 범주형 입력이 없어 One-hot은 실제로 필요하지 않았다. 포함·제외 시나리오 각각 학습 자료에서만 전처리 통계를 구했다.</p>',
        table(missing),
        '<h2>6. 피처 엔지니어링과 결정 근거</h2>', table(dictionary),
        '<p>최근 90일은 (T-90,T], 직전 90일은 (T-180,T-90]로 정의했다. 모든 구매 간격은 서로 다른 구매일 사이의 차이다. 비율의 분모가 0이면 결측 및 분모 0 표시로 처리했다. gap_std는 과거 간격이 하나뿐이어도 결측이다. 첫 구매일은 자료에서 처음 관측한 구매일이며 실제 가입일을 뜻하지 않는다. 양의 구매금액만 있는 자료이므로 빈도·금액의 직전 90일 분모 0 표시는 완전히 같다. 결측 표시와 gap_available도 일부 중복된다. 이번에는 합의한 생성안을 유지하고 12단계 피처 선별 검토 대상으로 기록했다.</p>',
        '<h2>7. X·y·분할과 가중치</h2>', table(inc), table(summary[summary.scenario.ne('included')]),
        '<p>기준일 현재 최근 구매 경과일 &lt;180인 고객만 포함했다. 정답은 (T,T+180] 안에 180일 연속 미구매 사건이 발생하는지이다. 구매가 마지막 구매일+180일에 있으면 이탈 사건으로 세지 않고, 그보다 늦으면 이후 재구매해도 사건을 유지한다. 분할 사이 10개 기준일은 제외하되 구매 원본은 과거 피처 계산에 유지했다.</p>',
        '<p>학습 마지막 기준일 2022-05-08까지 불만 날짜 10개 이상이 다른 고객과 전부 같은 고객 4,034명을 고정해 제외 시나리오를 만들었다. 학습 가중치는 고객별 학습 등장 횟수의 역수이며 평균 1로 정규화했다. 따라서 시나리오 안에서 고객별 총 가중치는 같다. 클래스 균형 가중치나 재표본추출은 적용하지 않았다.</p>',
        '<h2>검증 및 다음 확인 사항</h2>',
        f'<p>검증 {len(checks)}건을 통과했다. 원본 해시·분할 구성 일치, 구간 간 정답 기간 분리, 미래 자료 제거 시 피처 불변, 독립 구매 간격 기반 학습 정답 일치, 180일 경계와 재구매 처리를 확인했다.</p>',
        '<p>다음 단계는 최근 구매일 규칙·LR·HistGradientBoosting·Random Forest의 학습 설정과 튜닝 예산을 사용자와 합의하는 것이다. 8~14단계 완료 후 15단계 진입 또는 2단계 재검토를 함께 결정한다.</p>',
        '<h2>해석 한계</h2><ul>' + ''.join(f'<li>{html.escape(s)}</li>' for s in limits) + '</ul>',
        '<p>원본: <a href="../../beer_data_audit/beer_purchases.csv">구매 CSV</a>, <a href="../../beer_data_audit/customer_complaints.csv">불만 CSV</a>. 공개 출처는 <a href="https://github.com/Datakortex/Datasets/tree/main/customer_churn_in_beer_industry">Datakortex 저장소</a>이며 원본 해시를 보관했다. 상세 수치와 전처리 통계·분할별 X/y는 이 보고서와 같은 폴더의 audit·eda·prepared에 저장했다.</p>']
    document = '<!doctype html><html lang="ko"><meta charset="utf-8"><title>' + title + '</title><style>body{max-width:1250px;margin:32px auto;padding:0 24px;font:15px/1.65 "Malgun Gothic",sans-serif;color:#172b3a}h1{font-size:27px}h2{margin-top:36px;font-size:21px}table{border-collapse:collapse;display:block;overflow:auto;margin:18px 0;font-size:12px}th,td{border-bottom:1px solid #dbe3e8;padding:8px;text-align:left;white-space:nowrap}th{background:#eaf2f6}img{max-width:100%;display:block;margin:24px 0}p{max-width:1100px}</style>' + ''.join(sections) + '</html>'
    (ROOT / '분석결과_1-7단계.html').write_text(document, encoding='utf-8')


def main():
    proposal = json.loads((PROPOSAL / 'split_proposal.json').read_text(encoding='utf-8'))
    p, c, audit = read_sources()
    excluded = repeated_ids(c, pd.Timestamp('2022-05-08'))
    csv(pd.DataFrame({'Customer_ID': sorted(excluded)}), 'audit/training_known_repeated_complaint_ids.csv')
    frames = []
    for split, key in [('train','train_dates'), ('validation','validation_dates'), ('test','test_dates')]:
        for date in proposal['cutoffs'][key]:
            t = pd.Timestamp(date)
            x = features_asof(p, c, t)
            y = make_labels(p, pd.Index(x.Customer_ID), t)
            x['target_churn_180'] = y.target_churn_180.to_numpy()
            x['prediction_date'], x['split'] = t, split
            x['outcome_window_start'] = t + pd.Timedelta(days=1)
            x['outcome_window_end'] = t + pd.Timedelta(days=180)
            x['excluded_by_training_known_template'] = x.Customer_ID.isin(excluded).astype(int)
            frames.append(x)
            print(f'Prepared {split} {date}: {len(x):,} rows (no target summaries)', flush=True)
    frame = pd.concat(frames, ignore_index=True)
    forbidden = {'Customer_ID','prediction_date','split','target_churn_180','outcome_window_start',
                 'outcome_window_end','excluded_by_training_known_template'}
    features = [f for f in frame if f not in forbidden]
    logcols = [f for f in features if f.startswith(('purchase_days_', 'spend_')) and not f.endswith(('change90','ratio90','previous90_zero'))]
    logcols += ['lifetime_purchase_days', 'lifetime_spend']
    tr = frame[frame.split.eq('train')]
    constant = [f for f in features if tr[f].nunique(dropna=False) <= 1]
    dictionary = build_dictionary(features, logcols, constant)
    csv(dictionary, 'feature_dictionary_and_decisions.csv')
    checks_out = checks(frame, p, c, features, proposal, None, excluded)
    summary, params = prepare_matrices(frame, features, logcols, excluded)
    findings = eda(frame, features, excluded)
    # Raw X and y are separate to make accidental label input harder.
    csv(frame.drop(columns='target_churn_180'), 'prepared/snapshots_features_and_membership.csv.gz')
    shutil.copy2(PROPOSAL / 'cutoff_calendar.csv', ROOT / 'cutoff_calendar.csv')
    save_json(ROOT / 'audit/source_quality.json', audit)
    save_json(ROOT / 'eda/train_findings.json', findings)
    manifest = {'status': 'stages_1_to_7_complete_no_predictive_model_training',
                'source_sha256': audit['source_sha256'],
                'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
                'split_counts': summary.to_dict('records'), 'candidate_numeric_features': len(features),
                'included_train_constants_removed': constant,
                'log1p_columns': logcols, 'template_cutoff': '2022-05-08', 'template_ids': len(excluded),
                'target_eda_scope': 'train only', 'test_outcomes_summarized': False,
                'predictive_models_trained': 0, 'verification_checks_passed': len(checks_out),
                'target_definition': 'Event in (T,T+180]; purchase exactly on last+180 prevents event; later return does not erase event',
                'next_step_requires_user_confirmation': 'Model parameters, tuning budget and evaluation-selection settings before stage 8'}
    save_json(ROOT / 'run_manifest.json', manifest)
    write_report(audit, summary, findings, dictionary, checks_out, manifest)
    print(summary.to_string(index=False), flush=True)
    print(json.dumps({'train_findings': findings, 'features': len(features), 'constants': constant,
                      'checks': len(checks_out), 'models_trained': 0}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
