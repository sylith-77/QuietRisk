"""Update only correlation figure annotations from saved training correlations."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import prepare_and_eda as prep

root = Path(__file__).resolve().parent
selected = ['recency_days', 'tenure_days', 'gap_median', 'gap_std', 'recency_to_median_gap',
            'purchase_days_90', 'purchase_days_180', 'spend_90', 'spend_180',
            'frequency_change90', 'frequency_ratio90', 'category_count180', 'digital_row_share180']
correlations = root/'eda/train_all_spearman.csv'
source_hash = hashlib.sha256(correlations.read_bytes()).hexdigest()
mat = pd.read_csv(correlations, index_col='feature').loc[selected, selected]
fig, ax = prep.plt.subplots(figsize=(11, 9))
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
fig.savefig(root/'figures/train_correlation.png', dpi=150)
prep.plt.close(fig)
assert hashlib.sha256(correlations.read_bytes()).hexdigest() == source_hash
manifest_path = root/'run_manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
manifest['figure_annotation_update'] = {'source':'eda/train_all_spearman.csv',
    'source_sha256':source_hash, 'display':'up to 2 decimal places, trailing zeros removed',
    'data_or_preprocessing_changed':False, 'predictive_models_trained':0}
manifest['preparation_script_sha256'] = hashlib.sha256((root/'prepare_and_eda.py').read_bytes()).hexdigest()
prep.save_json(manifest_path, manifest)
print('Annotated 169 cells from saved training correlations. No data changes or model training.')
