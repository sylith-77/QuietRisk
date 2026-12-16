"""Compute independent approved RF candidates while the main run handles depth-8.

Same inputs, seeds and parameters; cached artifacts are reused by main. No agent,
new model settings or extra search candidates. Stop dispatching before main moves
past shallow RF candidates, avoiding concurrent writes to a candidate.
"""
import json
import pandas as pd
import run_comparison as run

names,rows,y,tie,groups=run.load()
plans=json.loads((run.ROOT/'feature_plans.json').read_text(encoding='utf-8'))
choice=json.loads((run.ROOT/'stage12_feature_choice.json').read_text(encoding='utf-8'))['selected_variant']
base=pd.read_csv(run.ROOT/'tables/recency_baseline_monthly.csv')
tail=[p for p in run.GRIDS['RF'] if p['max_depth'] is None and p['min_samples_leaf'] in [30,80]]
for params in tail:
    progress=pd.read_csv(run.ROOT/'tables/stage13_tuning_progress.csv')
    if int(progress.family.eq('RF').sum())>=6:
        print('Stopped helper dispatch: main has reached unrestricted-depth candidates.',flush=True)
        break
    run.fit_one('included','RF',choice,params,plans,names,y,tie,groups,base)
print('Approved independent RF precomputation done.',flush=True)
