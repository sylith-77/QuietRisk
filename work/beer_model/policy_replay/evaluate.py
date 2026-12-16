"""User-approved policy-only replay of 12 fixed basic models.

Latest explicit budget: common recency<90 cohort, 378/391/370/370/314=1823.
No fitting, tuning, test access, feature changes or definition selection.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'definition_comparison'
for d in ['tables','selections','figures']:
    (ROOT/d).mkdir(exist_ok=True)
BUDGET=[378,391,370,370,314]
SEED=20261029
CHECKS=[]


def check(name,ok,detail=''):
    assert ok,name
    CHECKS.append({'check':name,'passed':bool(ok),'detail':detail})


def csv(frame,name):
    frame.to_csv(ROOT/'tables'/name,index=False,encoding='utf-8-sig')


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')


def replay(rows,scores,ties,groups,policy,duration,method):
    history={}
    monthly=[]
    selected_frames=[]
    for (date,ix),budget in zip(groups,BUDGET):
        ids=rows.Customer_ID.to_numpy()
        blocked=np.array([cid in history and (date-history[cid]).days<180 for cid in ids[ix]],bool)
        allowed=ix[~blocked] if policy=='cooldown180' else ix
        check(f'{method} {policy} {date.date()} enough eligible customers',len(allowed)>=budget)
        chosen=allowed[np.lexsort((ties[allowed],-scores[allowed]))[:budget]]
        last_dates=pd.Series([history.get(ids[i],pd.NaT) for i in chosen],index=chosen,dtype='datetime64[ns]')
        repeat_count=int(((date-last_dates).dt.days<180).sum())
        part=rows.iloc[chosen][['Customer_ID','prediction_date',f'y_D{duration}',f'event_D{duration}']].copy()
        part=part.rename(columns={f'y_D{duration}':'target',f'event_D{duration}':'event_date'})
        part['method'],part['policy'],part['D']=method,policy,duration
        part['score']=scores[chosen]
        part['previous_selection_date']=last_dates.to_numpy()
        part['repeated_within180']=(date-last_dates).dt.days.lt(180).to_numpy()
        part['lead_days']=(part.event_date-part.prediction_date).dt.days
        selected_frames.append(part)
        hits=int(part.target.sum())
        monthly.append({'D':duration,'method':method,'policy':policy,'prediction_date':str(date.date()),
                        'population':len(ix),'blocked_in_pool':int(blocked.sum()),'eligible':len(allowed),
                        'selected':budget,'hits':hits,'precision':hits/budget,
                        'repeated_slots':repeat_count,'newly_selected_slots':budget-repeat_count})
        # Update everyone selected, never use labels or event dates to manage history.
        for cid in ids[chosen]:
            history[cid]=date
    selected=pd.concat(selected_frames,ignore_index=True).sort_values(['prediction_date','Customer_ID'])
    first=selected.drop_duplicates('Customer_ID',keep='first')
    positive=selected[selected.target.eq(1)]
    first_tp=positive.drop_duplicates('Customer_ID',keep='first')
    first_positive=first[first.target.eq(1)]
    lead=first_positive.lead_days
    tp_lead=first_tp.lead_days
    summary={'D':duration,'method':method,'policy':policy,'selected':len(selected),
             'unique_selected_customers':int(selected.Customer_ID.nunique()),'hits':int(selected.target.sum()),
             'unique_hit_customers':int(positive.Customer_ID.nunique()),
             'duplicate_slots':int(len(selected)-selected.Customer_ID.nunique()),
             'repeated_customers':int(selected.Customer_ID.value_counts().gt(1).sum()),
             'precision':float(selected.target.mean()),
             'first_selection_hit_customers':len(first_positive),
             'first_selection_no_event_withinH':int(first.target.eq(0).sum()),
             'first_selection_lead_mean':float(lead.mean()),'first_selection_lead_median':float(lead.median()),
             'first_selection_lead_p25':float(lead.quantile(.25)),'first_selection_lead_p75':float(lead.quantile(.75)),
             'first_valid_hit_lead_median':float(tp_lead.median()),
             'first_selection_negative_later_selected_positive_customers':int(len(first_tp)-len(first_positive))}
    check(f'{method} {policy} equal budget',len(selected)==1823)
    check(f'{method} {policy} duplicate slot reconciliation',sum(r['repeated_slots'] for r in monthly)==summary['duplicate_slots'])
    check(f'{method} {policy} observed positive event lead within H',positive.lead_days.between(1,180).all())
    if policy=='cooldown180':
        check(f'{method} cooldown180 no repeat and hit/unique equivalence',
              summary['duplicate_slots']==0 and summary['hits']==summary['unique_hit_customers'])
    key=f'D{duration}_{method}_{policy}'
    selected.to_csv(ROOT/'selections'/f'{key}.csv.gz',index=False)
    return summary,pd.DataFrame(monthly),selected


def event_leads(model,rule):
    # Same customer AND same actual event, earliest valid selection for that event.
    def first_events(records,prefix):
        pos=records[records.target.eq(1)].copy()
        out=pos.groupby(['Customer_ID','event_date'],as_index=False).prediction_date.min()
        out[prefix+'_lead_days']=(out.event_date-out.prediction_date).dt.days
        return out.rename(columns={'prediction_date':prefix+'_selection_date'})
    paired=first_events(model,'model').merge(first_events(rule,'rule'),on=['Customer_ID','event_date'])
    paired['extra_lead_days']=paired.model_lead_days-paired.rule_lead_days
    if len(paired)==0:
        return paired,{'matched_events':0,'median_extra_lead_days':None,'mean_extra_lead_days':None,
                       'model_earlier_events':0,'same_day_events':0,'model_later_events':0}
    return paired,{'matched_events':len(paired),'median_extra_lead_days':float(paired.extra_lead_days.median()),
                   'mean_extra_lead_days':float(paired.extra_lead_days.mean()),
                   'model_earlier_events':int(paired.extra_lead_days.gt(0).sum()),
                   'same_day_events':int(paired.extra_lead_days.eq(0).sum()),
                   'model_later_events':int(paired.extra_lead_days.lt(0).sum())}


def main():
    frame=pd.read_csv(SOURCE/'prepared/common_snapshots_train_validation.csv.gz',dtype={'Customer_ID':str},
                       parse_dates=['prediction_date','event_D90','event_D180'])
    rows=frame[frame.split.eq('validation')&frame.has_record_before_cutoff.eq(0)].reset_index(drop=True)
    ties=np.array([int.from_bytes(hashlib.sha256(f'{SEED}:{cid}'.encode()).digest()[:8],'big') for cid in rows.Customer_ID],dtype=np.uint64)
    groups=[(date,np.flatnonzero(rows.prediction_date.eq(date).to_numpy())) for date in sorted(rows.prediction_date.unique())]
    check('Approved cohort and monthly quotas',len(rows)==9358 and rows.Customer_ID.nunique()==3027 and sum(BUDGET)==1823)
    hashes={}
    results={}
    totals=[]
    months=[]
    for duration in [180,90]:
        all_scores={'Recency':rows.recency_days.to_numpy(dtype=float)}
        for regime in ['all_customers','quiet_only']:
            for family in ['LR','HistGB','RF']:
                method=f'{regime}_{family}'
                path=SOURCE/'scores'/f'D{duration}_{method}.npz'
                all_scores[method]=np.load(path)['scores']
                hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
                check(f'D{duration} {method} valid frozen scores',len(all_scores[method])==len(rows) and np.isfinite(all_scores[method]).all())
        for method,scores in all_scores.items():
            for policy in ['repeat_allowed','cooldown180']:
                total,monthly,selected=replay(rows,scores,ties,groups,policy,duration,method)
                totals.append(total)
                months.append(monthly)
                results[(duration,method,policy)]=(total,monthly,selected)
        # Outcome blinding check: swapping all labels/dates does not change selection.
        # replay uses only IDs/dates/scores before outcome lookup; check masks via score-only engine.
        for method,scores in all_scores.items():
            chosen_expected=[]
            history={}
            for (date,ix),budget in zip(groups,BUDGET):
                order=ix[np.lexsort((ties[ix],-scores[ix]))]
                picked=[]
                for i in order:
                    cid=rows.Customer_ID.iat[i]
                    if cid not in history or (date-history[cid]).days>=180:
                        picked.append(i)
                    if len(picked)==budget:
                        break
                chosen_expected.extend((str(date.date()),rows.Customer_ID.iat[i]) for i in picked)
                for i in picked:
                    history[rows.Customer_ID.iat[i]]=date
            actual=results[(duration,method,'cooldown180')][2]
            actual_keys=set(zip(actual.prediction_date.dt.strftime('%Y-%m-%d'),actual.Customer_ID))
            check(f'D{duration} {method} independent score-only policy matches',set(chosen_expected)==actual_keys)
    comparisons=[]
    paired_all=[]
    delta_months=[]
    for duration in [180,90]:
        for regime in ['all_customers','quiet_only']:
            for family in ['LR','HistGB','RF']:
                method=f'{regime}_{family}'
                for policy in ['repeat_allowed','cooldown180']:
                    model,m,selected=results[(duration,method,policy)]
                    base,bm,rule=results[(duration,'Recency',policy)]
                    modelids=set(selected.loc[selected.target.eq(1),'Customer_ID'])
                    ruleids=set(rule.loc[rule.target.eq(1),'Customer_ID'])
                    paired,leads=event_leads(selected,rule)
                    paired['D'],paired['method'],paired['policy']=duration,method,policy
                    paired_all.append(paired)
                    old=results[(duration,method,'repeat_allowed')][0]
                    row={'D':duration,'regime':regime,'family':family,'method':method,'policy':policy,
                         'hits':model['hits'],'rule_hits':base['hits'],
                         'delta_hits':model['hits']-base['hits'],
                         'unique_hit_customers':len(modelids),'rule_unique_hit_customers':len(ruleids),
                         'delta_unique_hit_customers':len(modelids)-len(ruleids),
                         'model_only_unique_hit_customers':len(modelids-ruleids),
                         'rule_only_unique_hit_customers':len(ruleids-modelids),
                         'duplicate_slots':model['duplicate_slots'],'rule_duplicate_slots':base['duplicate_slots'],
                         'duplicate_slots_reduced_vs_own_repeat':old['duplicate_slots']-model['duplicate_slots'],
                         'policy_gain_unique_vs_own_repeat':model['unique_hit_customers']-old['unique_hit_customers'],
                         'first_selection_lead_median':model['first_selection_lead_median'],
                         'rule_first_selection_lead_median':base['first_selection_lead_median'],
                         'first_selection_lead_p25':model['first_selection_lead_p25'],
                         'first_selection_lead_p75':model['first_selection_lead_p75'],**leads}
                    check(f'D{duration} {method} {policy} gained/lost unique reconciliation',
                          row['model_only_unique_hit_customers']-row['rule_only_unique_hit_customers']==row['delta_unique_hit_customers'])
                    mm=m.copy()
                    mm['rule_hits']=bm.hits.to_numpy()
                    mm['delta_hits']=mm.hits-mm.rule_hits
                    row['worst_month_delta']=int(mm.delta_hits.min())
                    row['months_better']=int(mm.delta_hits.gt(0).sum())
                    row['months_worse']=int(mm.delta_hits.lt(0).sum())
                    comparisons.append(row)
                    delta_months.append(mm)
    totals=pd.DataFrame(totals)
    comparisons=pd.DataFrame(comparisons)
    monthly=pd.concat(months,ignore_index=True)
    csv(totals,'strategy_totals.csv')
    csv(comparisons,'model_vs_same_policy_rule.csv')
    csv(monthly,'strategy_monthly.csv')
    csv(pd.concat(delta_months,ignore_index=True),'model_vs_rule_monthly.csv')
    csv(pd.concat(paired_all,ignore_index=True),'same_event_paired_lead_times.csv')
    # Per-definition ranking is reporting only, no final policy/model decision.
    ranking=comparisons[comparisons.policy.eq('cooldown180')].sort_values(
        ['D','delta_unique_hit_customers','worst_month_delta'],ascending=[False,False,False])
    csv(ranking,'cooldown_policy_primary_ranking.csv')
    csv(pd.DataFrame(CHECKS),'verification_checks.csv')
    manifest={'status':'policy_only_stage1_2_complete_awaiting_user_tuning_scope_decision',
              'predictive_models_trained':0,'tuning_performed':False,'test_evaluated':False,
              'fixed_models_replayed':12,'D_primary':180,'D_auxiliary':90,'H':180,
              'cohort':'same existing common recency<90 cohort, train/validation unchanged',
              'validation_rows':len(rows),'validation_unique_customers':int(rows.Customer_ID.nunique()),
              'approved_budget_latest_user_reply':BUDGET,'total_budget':sum(BUDGET),
              'cooldown_days':180,'all_selected_customers_blocked':True,
              'history_initialized_empty':True,'independent_history_per_method':True,
              'score_sha256':hashes,'verification_checks_passed':len(CHECKS),
              'limits':['Observed policy replay, not causal evidence that contacting customers prevents churn.',
                        'Fixed validation data have been used in prior experiments; no independent test confirmation.',
                        'Lead-time medians over different detected customers have composition differences; paired same-event comparisons supplied.',
                        'Initial selection with no event within H is censored for lead-time summary, never assigned zero lead.',
                        'Common recency<90 cohort differs from natural D180 recency<180 operating population.',
                        'Data provenance and complaint record-date semantics remain unverified.']}
    dump(ROOT/'run_manifest.json',manifest)
    print(ranking[['D','regime','family','unique_hit_customers','rule_unique_hit_customers','delta_unique_hit_customers',
                    'model_only_unique_hit_customers','rule_only_unique_hit_customers','duplicate_slots_reduced_vs_own_repeat',
                    'first_selection_lead_median','rule_first_selection_lead_median','median_extra_lead_days']].to_string(index=False))
    print('No training or tuning. Checks:',len(CHECKS))


if __name__=='__main__':
    main()
