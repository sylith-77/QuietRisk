"""Training-only collinearity diagnostics; no predictive models or input edits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'collinearity'
OUT.mkdir(exist_ok=True)
loaded = np.load(ROOT/'prepared/included/X_train_LR.npz')
X, names = loaded['X'], loaded['feature_names'].tolist()
weights = pd.read_csv(ROOT/'prepared/included/rows_train.csv.gz',usecols=['sample_weight']).sample_weight.to_numpy()


def diagnose(x, columns, w=None):
    if w is None:
        w = np.ones(len(x))
    w = w/w.sum()
    z = x - np.average(x,axis=0,weights=w)
    scales = np.sqrt(np.average(z*z,axis=0,weights=w))
    assert (scales>0).all()
    z = z/scales
    corr = (z.T*w)@z
    eig, vec = np.linalg.eigh(corr)
    tol = 1e-10*max(1,float(eig.max()))
    good = eig>tol
    null_loading = (vec[:,~good]**2).sum(axis=1)
    invdiag = ((vec[:,good]**2)/eig[good]).sum(axis=1)
    vif = np.where(null_loading>1e-9,np.inf,invdiag)
    records = pd.DataFrame({'feature':columns,'VIF':vif,'exact_dependency':null_loading>1e-9})
    rank = int(good.sum())
    return {'columns':len(columns),'rank_centered':rank,'rank_deficiency':len(columns)-rank,
            'condition_number_standardized_X':None if rank<len(columns) else float(np.sqrt(eig.max()/eig.min())),
            'infinite_VIF_features':int(np.isinf(vif).sum()),'finite_VIF_over_5':int(((vif>5)&np.isfinite(vif)).sum()),
            'finite_VIF_over_10':int(((vif>10)&np.isfinite(vif)).sum())}, records, corr


raw, full_vif, corr = diagnose(X,names)
pairs=[]
for i,a in enumerate(names):
    for j in range(i+1,len(names)):
        if np.isclose(abs(corr[i,j]),1,atol=1e-10,rtol=0):
            pairs.append({'feature_a':a,'feature_b':names[j],
                          'Pearson_on_transformed_input':float(corr[i,j]),
                          'relation':'equal up to scaling' if corr[i,j]>0 else 'complement / opposite after centering'})
removal={
    'gap_median__missing':'Exactly 1-gap_available before standardization',
    'gap_mean__missing':'Same missing status as gap_median; gap_available retained',
    'recency_to_median_gap__missing':'Same missing status as gap_median; gap_available retained',
    'spend_previous90_zero':'Same as frequency_previous90_zero because all revenues are positive',
    'frequency_ratio90__missing':'Same as frequency_previous90_zero',
    'spend_ratio90__missing':'Same as frequency_previous90_zero',
    'category_share180_Accessories':'Equals 1-Beer share-Snacks share; information reconstructible',
}
keep=[n for n in names if n not in removal]
idx=[names.index(n) for n in keep]
reduced, reduced_vif, _ = diagnose(X[:,idx],keep)
weighted, weighted_vif, _ = diagnose(X[:,idx],keep,weights)
extra_drop=['gap_mean']
small=[n for n in keep if n not in extra_drop]
small_stats, small_vif, _=diagnose(X[:,[names.index(n) for n in small]],small)
for filename, data in [('full_37_VIF.csv',full_vif),('diagnostic_only_30_VIF.csv',reduced_vif),
                        ('diagnostic_only_30_customer_weighted_VIF.csv',weighted_vif),
                        ('diagnostic_only_29_without_gap_mean_VIF.csv',small_vif),
                        ('exact_pair_dependencies.csv',pd.DataFrame(pairs)),
                        ('proposed_redundancy_removals.csv',pd.DataFrame(list(removal.items()),columns=['feature','reason']))]:
    data.to_csv(OUT/filename,index=False,encoding='utf-8-sig')
result={'scope':'included scenario training X only; targets/validation/test not read',
        'original':raw,'diagnostic_after_seven_information_preserving_removals':reduced,
        'diagnostic_after_removals_customer_weighted':weighted,
        'diagnostic_after_additional_gap_mean_removal':small_stats,
        'top_VIF_after_seven_removals':reduced_vif.sort_values('VIF',ascending=False).head(12).to_dict('records'),
        'top_weighted_VIF_after_seven_removals':weighted_vif.sort_values('VIF',ascending=False).head(12).to_dict('records'),
        'prepared_inputs_changed':False,'predictive_models_trained':0,
        'method':'VIF from centered standardized Gram eigendecomposition. Null-space participation implies infinite VIF; never use pseudoinverse diagonal alone as finite VIF on singular inputs.',
        'thresholds':'5 and 10 are diagnostic flags, not automatic feature-selection rules'}
(OUT/'diagnostic_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(result,indent=2,ensure_ascii=False))
