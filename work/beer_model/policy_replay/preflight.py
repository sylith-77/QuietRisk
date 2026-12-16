"""Label-free feasibility check only: no performance metrics or model fitting."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'definition_comparison'
f=pd.read_csv(SOURCE/'prepared/common_snapshots_train_validation.csv.gz',
              usecols=['Customer_ID','prediction_date','split','has_record_before_cutoff','recency_days'],
              dtype={'Customer_ID':str},parse_dates=['prediction_date'])
f=f[f.split.eq('validation')&f.has_record_before_cutoff.eq(0)].reset_index(drop=True)
ties=np.array([int.from_bytes(hashlib.sha256(('20261029:'+cid).encode()).digest()[:8],'big') for cid in f.Customer_ID],dtype=np.uint64)
groups=[(t,np.flatnonzero(f.prediction_date.eq(t).to_numpy())) for t in sorted(f.prediction_date.unique())]
scores={'Recency':f.recency_days.to_numpy(dtype=float)}
for duration in [180,90]:
    for regime in ['all_customers','quiet_only']:
        for family in ['LR','HistGB','RF']:
            key=f'D{duration}_{regime}_{family}'
            s=np.load(SOURCE/'scores'/f'{key}.npz')['scores']
            assert len(s)==len(f)
            scores[key]=s
budgets={'approved_for_wider_population_2693':[546,549,533,535,530],
         'common_population_guaranteed_1823':[378,391,370,370,314]}
records=[]
for budget,ks in budgets.items():
    for method,s in scores.items():
        history={}
        for (date,idx),k in zip(groups,ks):
            eligible=np.array([i for i in idx if f.Customer_ID.iloc[i] not in history or
                               (date-history[f.Customer_ID.iloc[i]]).days>=180],dtype=int)
            order=eligible[np.lexsort((ties[eligible],-s[eligible]))]
            chosen=order[:k]
            records.append({'budget':budget,'method':method,'prediction_date':str(date.date()),
                            'population':len(idx),'requested':k,'eligible':len(eligible),
                            'feasible':len(eligible)>=k,'shortfall':max(0,k-len(eligible))})
            for cid in f.Customer_ID.iloc[chosen]:
                history[cid]=date
pd.DataFrame(records).to_csv(ROOT/'budget_feasibility.csv',index=False,encoding='utf-8-sig')
result={'scope':'label-free budget feasibility only; no fit or outcome scoring',
        'common_validation_rows':len(f),'unique_customers':int(f.Customer_ID.nunique()),
        'budget_feasibility':pd.DataFrame(records).groupby('budget').agg(
            infeasible_method_months=('feasible',lambda x:int((~x).sum())),
            maximum_shortfall=('shortfall','max')).reset_index().to_dict('records')}
(ROOT/'preflight_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
print(pd.DataFrame(records).query('shortfall>0').to_string(index=False))
