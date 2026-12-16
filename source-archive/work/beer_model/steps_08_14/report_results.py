"""Build and verify stage-14 validation report; no test access or new training."""
from pathlib import Path
import json
import html
import math
import hashlib
import ast
import joblib
import numpy as np
import pandas as pd
import run_comparison as run

ROOT=Path(__file__).resolve().parent


def table(df):
    return df.to_html(index=False,border=0,float_format=lambda v:f'{v:,.4f}')


def main():
    manifest=json.loads((ROOT/'run_manifest.json').read_text(encoding='utf-8'))
    leader=json.loads((ROOT/'validation_leader.json').read_text(encoding='utf-8'))
    feature=json.loads((ROOT/'stage12_feature_choice.json').read_text(encoding='utf-8'))
    plans=json.loads((ROOT/'feature_plans.json').read_text(encoding='utf-8'))
    settings=json.loads((ROOT/'approved_execution_settings.json').read_text(encoding='utf-8'))
    settings['complete_default_estimator_parameters']={family:run.estimator(family,p).get_params()
                                                       for family,p in settings['defaults'].items()}
    run.dump(ROOT/'approved_execution_settings.json',settings)
    total=pd.read_csv(ROOT/'tables/stage14_total_top20_comparison.csv')
    monthly=pd.read_csv(ROOT/'tables/stage14_monthly_top20_comparison.csv')
    original=pd.read_csv(ROOT/'tables/stage08_09_baseline37.csv')
    comparisons=pd.read_csv(ROOT/'tables/stage11_12_feature_comparison_included.csv')
    fits=pd.read_csv(ROOT/'tables/all_fits.csv')
    base=pd.read_csv(ROOT/'tables/recency_baseline_monthly.csv')
    for df in [total,monthly,original,comparisons,fits,base]:
        df['Lift']=df.precision/(df.churn_events/df.n)
    for df,name in [(total,'stage14_total_top20_comparison.csv'),(monthly,'stage14_monthly_top20_comparison.csv'),
                    (original,'stage08_09_baseline37.csv'),(comparisons,'stage11_12_feature_comparison_included.csv'),
                    (fits,'all_fits.csv'),(base,'recency_baseline_monthly.csv')]:
        run.csv(df,name)
    manifest['baseline_total']['Lift']=manifest['baseline_total']['precision']/(manifest['baseline_total']['churn_events']/manifest['baseline_total']['n'])
    reasons=pd.read_csv(ROOT/'tables/feature_removal_reasons.csv')
    grouped=pd.read_csv(ROOT/'tables/grouped_permutation_importance_summary.csv')
    vif=pd.read_csv(ROOT/'tables/VIF_by_variant.csv')
    chosen=feature['selected_variant']
    winner=leader['included_validation_leader']
    family=winner['family']
    checks=[]
    def check(name,ok):
        assert ok,name
        checks.append({'check':name,'passed':bool(ok)})
    check('No test evaluation or final model confirmation',
          manifest['test_files_read'] is False and manifest['final_model_confirmed'] is False)
    names,rows,y,tie,groups=run.load()
    for scenario in ['included','excluded_training_known']:
        sub=monthly[monthly.scenario.eq(scenario)]
        for f in ['LR','HistGB','RF']:
            r=total[(total.scenario==scenario)&(total.family==f)].iloc[0]
            part=sub[sub.family.eq(f)].sort_values('prediction_date')
            check(scenario+' '+f+' same monthly cohort and budgets as recency',
                  np.array_equal(part.n,base.n) and np.array_equal(part.selected,base.selected))
            check(scenario+' '+f+' monthly totals reconcile',
                  int(part.hits.sum())==int(r.hits) and int(part.delta_hits_vs_recency.sum())==int(r.delta_hits_vs_recency))
            inc=total[(total.scenario=='included')&(total.family==f)].iloc[0]
            check(scenario+' '+f+' included-selected hyperparameters transferred unchanged',r.parameters==inc.parameters)
            bundle=joblib.load(ROOT/'models'/f'{r["key"]}.joblib')
            cols=[names.index(n) for n in bundle['features']]
            kind='LR' if f=='LR' else 'tree'
            with run.threadpool_limits(limits=4):
                predicted=bundle['estimator'].predict_proba(run.DATA[scenario]['validation_'+kind][:,cols])[:,1]
            saved=np.load(ROOT/'scores'/f'{r["key"]}.npz')['scores']
            check(scenario+' '+f+' saved model reproduces validation scores',np.allclose(predicted,saved,atol=1e-12))
    check('All fits use train-only model metadata',all(joblib.load(ROOT/'models'/f'{k}.joblib')['training_scope'].startswith('train only') for k in total.key))
    check('LR optimizations converged before iteration limit',fits.loc[fits.family.eq('LR'),'LR_iterations'].lt(3000).all())
    check('Every approved included tuning candidate evaluated',len(pd.read_csv(ROOT/'tables/stage13_tuning_progress.csv'))==29)
    run.csv(pd.DataFrame(checks),'verification_checks.csv')
    manifest['stage14_verification_checks_passed']=len(checks)
    run.dump(ROOT/'run_manifest.json',manifest)
    # One row per feature: final shared input decision plus reconstructibility and reasons.
    original_names=plans['original37']
    ledger=[]
    redundant=dict(pd.read_csv(run.PREP/'collinearity/proposed_redundancy_removals.csv').values)
    comp=plans['vif_compact']
    for f in original_names:
        removed=f not in plans[chosen]
        if not removed:
            reason='Retained in selected validation feature plan; not evidence of individual causal importance'
        elif f in redundant:
            reason=redundant[f]
        elif f=='gap_mean':
            reason='Assess correlated purchase-gap mean removal while retaining median and irregularity'
        else:
            reason='Train-only VIF reduction; see VIF_reduction_trace.csv and controlled validation comparison'
        ledger.append({'feature':f,'selected_variant':chosen,'decision':'remove' if removed else 'keep',
                        'reason':reason,'present_original37':True,'present_deduplicated30':f in plans['deduplicated30'],
                        'present_cadence29':f in plans['cadence29'],'present_vif_compact':f in comp})
    run.csv(pd.DataFrame(ledger),'stage12_feature_decision_ledger.csv')
    # Paired comparison: only feature set changes, same training data/default hyperparameters.
    deltas=comparisons.copy()
    base37=original[original.scenario.eq('included')].set_index('family')
    deltas['delta_hits_vs_original37_same_family']=deltas.apply(lambda r:int(r.hits-base37.loc[r.family,'hits']),axis=1)
    deltas['delta_AP_vs_original37_same_family']=deltas.apply(lambda r:float(r.AP-base37.loc[r.family,'AP']),axis=1)
    run.csv(deltas,'feature_change_effect_same_parameters.csv')
    default_all=fits[fits.apply(lambda r:ast.literal_eval(r.parameters)==settings['defaults'][r.family],axis=1)]
    default_all=default_all.drop_duplicates(['family','scenario','variant']).copy()
    base_by_scenario=original.set_index(['scenario','family'])
    default_all['delta_hits_vs_original37_same_family']=default_all.apply(
        lambda r:int(r.hits-base_by_scenario.loc[(r.scenario,r.family),'hits']),axis=1)
    run.csv(default_all,'feature_change_effect_both_scenarios.csv')
    # Compare tuned winners with both original37 defaults and selected-feature defaults.
    progress=[]
    for _,r in total.iterrows():
        b=original[(original.family==r.family)&(original.scenario==r.scenario)].iloc[0]
        selected_defaults=fits[(fits.family==r.family)&(fits.scenario==r.scenario)&(fits.variant==chosen)]
        default_params=settings['defaults'][r.family]
        default_row=next(a for _,a in selected_defaults.iterrows() if ast.literal_eval(a.parameters)==default_params)
        progress.append({'family':r.family,'scenario':r.scenario,'original37_default_hits':int(b.hits),
                         'selected_features_default_hits':int(default_row.hits),'selected_features_tuned_hits':int(r.hits),
                         'feature_change_hits':int(default_row.hits-b.hits),'tuning_change_hits':int(r.hits-default_row.hits),
                         'overall_change_vs_original37':int(r.hits-b.hits)})
    progress=pd.DataFrame(progress)
    run.csv(progress,'feature_vs_tuning_effect.csv')
    # Fixed-budget error analysis: membership in overall top20, not top20 per stratum.
    error_rows=[]
    ix=names.index('recency_days')
    gx=names.index('gap_median')
    ga=names.index('gap_available')
    tree=run.DATA['included']['validation_tree']
    recency=tree[:,ix]
    gap=tree[:,gx]
    available=tree[:,ga]>0
    base_scores=recency
    _,_,base_mask=run.ranking(y,base_scores,tie,groups)
    strata={
        'recency_0_30':recency<=30,
        'recency_31_60':(recency>30)&(recency<=60),
        'recency_61_90':(recency>60)&(recency<=90),
        'recency_91_120':(recency>90)&(recency<=120),
        'recency_121_179':recency>120,
        'gap_unknown':~available,
        'gap_at_most_60':available&(gap<=60),
        'gap_61_180':available&(gap>60)&(gap<=180),
        'gap_over_180':available&(gap>180),
    }
    for _,r in total.iterrows():
        mask=np.load(ROOT/'scores'/f'{r["key"]}.npz')['selected']
        for label,condition in strata.items():
            bh=int((base_mask&condition&(y==1)).sum())
            mh=int((mask&condition&(y==1)).sum())
            error_rows.append({'family':r.family,'scenario':r.scenario,'stratum':label,
               'rows':int(condition.sum()),'events':int((condition&(y==1)).sum()),
               'recency_selected':int((base_mask&condition).sum()),'model_selected':int((mask&condition).sum()),
               'recency_hits':bh,'model_hits':mh,'delta_hits':mh-bh,
               'model_only_hits':int((mask&~base_mask&condition&(y==1)).sum()),
               'recency_only_hits':int((base_mask&~mask&condition&(y==1)).sum())})
    errors=pd.DataFrame(error_rows)
    run.csv(errors,'validation_error_strata.csv')
    # Visuals: all numbers are validation; no test scores exist in this run.
    inc=monthly[monthly.scenario.eq('included')]
    dates=base.prediction_date.str.slice(0,7).tolist()
    fig,ax=run.plt.subplots(figsize=(11,5))
    x=np.arange(5)
    for i,f in enumerate(['LR','HistGB','RF']):
        part=inc[inc.family.eq(f)].sort_values('prediction_date')
        bars=ax.bar(x+(i-1)*.25,part.delta_hits_vs_recency,width=.25,label=f)
        ax.bar_label(bars,fmt='%+d',fontsize=9,padding=3)
    ax.axhline(0,color='#555',linewidth=.8)
    ax.set_xticks(x,dates)
    ax.set(ylabel='최근 구매일 규칙 대비 추가 발견 건수',title='검증 구간 월별 상위 20% — 포함 조건, 튜닝 후')
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'figures/monthly_additional_hits.png',dpi=150)
    run.plt.close(fig)
    fig,ax=run.plt.subplots(figsize=(10,5))
    colors=['#305f7a','#db8b35','#4d8b6b','#8c6fa7']
    variants=list(plans)
    for i,v in enumerate(variants):
        part=comparisons[comparisons.variant.eq(v)].set_index('family').loc[['LR','HistGB','RF']]
        bars=ax.bar(np.arange(3)+(i-1.5)*.19,part.delta_hits_vs_recency,width=.19,
                    label=f'{v} ({len(plans[v])})',color=colors[i])
        ax.bar_label(bars,fmt='%+d',fontsize=8,padding=3)
    ax.axhline(0,color='#555',linewidth=.8)
    ax.set_xticks(np.arange(3),['LR','HistGB','RF'])
    ax.set(ylabel='최근 구매일 규칙 대비 추가 발견 건수',title='피처 변경 효과 — 포함 조건, 같은 기본 하이퍼파라미터')
    ax.legend(fontsize=8,ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT/'figures/feature_comparison.png',dpi=150)
    run.plt.close(fig)
    fig,ax=run.plt.subplots(figsize=(10,5))
    for i,s in enumerate(['included','excluded_training_known']):
        part=total[total.scenario.eq(s)].set_index('family').loc[['LR','HistGB','RF']]
        bars=ax.bar(np.arange(3)+(i-.5)*.34,part.delta_hits_vs_recency,width=.34,
                    label='반복 불만 고객 포함' if i==0 else '반복 불만 고객 제외')
        ax.bar_label(bars,fmt='%+d',padding=3)
    ax.set_xticks(np.arange(3),['LR','HistGB','RF'])
    ax.axhline(0,color='#555',linewidth=.8)
    ax.set(ylabel='최근 구매일 규칙 대비 추가 발견 건수',title='같은 설정의 포함·제외 비교 — 검증 상위 20%')
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'figures/exclusion_comparison.png',dpi=150,bbox_inches='tight',pad_inches=.15)
    run.plt.close(fig)
    winning_months=monthly[monthly.family.eq(family)].pivot(index='prediction_date',columns='scenario',values='hits').reset_index()
    winning_months=winning_months.merge(base[['prediction_date','n','selected','hits']],on='prediction_date')
    winning_months['included_delta']=winning_months.included-winning_months.hits
    winning_months['excluded_delta']=winning_months.excluded_training_known-winning_months.hits
    run.csv(winning_months,'validation_leader_monthly_comparison.csv')
    monthly_tables={}
    for scenario in ['included','excluded_training_known']:
        wide=base[['prediction_date','n','selected','hits']].rename(columns={'hits':'recency_hits'}).copy()
        for f in ['LR','HistGB','RF']:
            part=monthly[(monthly.scenario==scenario)&(monthly.family==f)][['prediction_date','hits','delta_hits_vs_recency']]
            wide=wide.merge(part.rename(columns={'hits':f+'_hits','delta_hits_vs_recency':f+'_delta'}),on='prediction_date')
        monthly_tables[scenario]=wide
        run.csv(wide,f'monthly_comparison_wide_{scenario}.csv')
    totals_display=total[['family','scenario','variant','feature_count','hits','delta_hits_vs_recency','precision','recall',
                          'Lift','AP','ROC_AUC','relative_hits_gain_percent','cluster_bootstrap_95_low','cluster_bootstrap_95_high',
                          'delta_unique_selected_churn_customers']]
    choices=total[['family','scenario','parameters']]
    feature_display=deltas[['family','variant','feature_count','hits','delta_hits_vs_recency',
                           'delta_hits_vs_original37_same_family','AP']].sort_values(['family','feature_count'],ascending=[True,False])
    rank=grouped[grouped.family.eq(family)].sort_values('hit_drop_mean',ascending=False)
    title='맥주 데이터 8~14단계 검증 결과'
    w=total[(total.family==family)&(total.scenario=='included')].iloc[0]
    selected_vif=vif[vif.variant.eq(chosen)]
    vif_note=(f'선택안 최대 VIF {selected_vif.VIF.max():.2f}' if len(selected_vif) else '원래 37개 입력에는 완전 선형 종속이 남아 있다')
    parts=[f'<h1>{title}</h1>',
      '<p>검증 구간에서 모델·피처·하이퍼파라미터를 비교했다. 14단계에서 중단했으며 최종 모델 확정·테스트 평가는 하지 않았다.</p>',
      f'<p>검증 후보 13,501건·고유 고객 3,479명에서 매월 상위 20%씩 총 {manifest["baseline_total"]["selected"]:,}건을 선정했다. 최근 구매일 규칙은 {manifest["baseline_total"]["hits"]:,}건을 찾았다. 검증 선두 {family}는 포함 조건에서 {int(w.hits):,}건으로 {int(w.delta_hits_vs_recency):+,}건을 더 찾았다. 합계는 고객 × 기준일이며 고유 고객 수가 아니다.</p>',
      '<h2>8~9. 37개 입력의 최초 기준 성능</h2>',
      table(original[['family','scenario','hits','delta_hits_vs_recency','precision','recall','AP','ROC_AUC','fit_seconds']]),
      '<p>학습 자료는 전체 고객이며 주 평가는 기준일까지 불만 기록 없는 고객이다. 고객별 학습 가중치 합을 같게 했다. 분할·전처리·정답 정의는 승인한 설정을 유지했다.</p>',
      '<h2>10. 피처 중요도</h2>', table(rank),
      '<p>37개 기준 모델에서 관련 피처를 묶어 같은 월 안에서 공동 순열을 적용했다. 각 묶음 3회이며 hit_drop은 섞었을 때 감소한 상위 20% 적중 수다. 음수는 섞은 뒤 오히려 증가한 경우다. 묶음 사이에도 관련성이 있어 인과적 기여나 독립 기여로 해석하지 않는다. 무불만 평가 집단의 불만 기록 여부는 상수여서 순열 중요도 0이어도 전체 학습에서 불필요하다는 뜻이 아니다. LR 표준화 계수·RF 불순도 중요도는 보조 파일로 저장했다.</p>',
      '<h2>11~12. EDA·다중공선성과 피처 선택</h2>',
      f'<p>37개 원안, 완전 중복 제거 30개, 구매 간격 평균 추가 제거 29개, 학습 VIF를 기준으로 줄인 {len(plans["vif_compact"])}개 안을 비교했다. VIF 안은 최근성·개인 구매주기 대비 지연·불만 기록 여부를 보존하고 나머지에서 최대 VIF 변수를 순차 제거해 10 이하로 낮췄다. 타겟을 보지 않고 후보를 정의했다. 이 방식은 연관성 감소를 위한 실험이며 예측에 유리함을 보장하지 않는다.</p>',
      table(feature_display),'<img src="figures/feature_comparison.png">',
      '<p>반복 불만 고객 제외 조건에서 같은 기본 설정을 적용한 피처 비교:</p>',
      table(default_all[default_all.scenario.eq('excluded_training_known')][['family','variant','feature_count','hits','delta_hits_vs_recency','delta_hits_vs_original37_same_family','AP']]),
      f'<p>포함 조건에서 승인한 순서(추가 발견 합계, 최악 월 추가 발견, AP, 단순성)로 공통 피처 안을 선택했다. 선택안: {chosen}, {len(plans[chosen])}개. {vif_note}. 이 선택은 검증 자료를 사용한 탐색 결과다.</p>',
      table(pd.DataFrame(ledger)),
      '<h2>13. 승인한 범위의 튜닝</h2>',
      '<p>LR C 5개, HistGB 12개, RF 12개로 포함 조건에서 총 29개 후보를 평가했다. 각 모델의 포함 조건 최적 설정을 제외 조건에 그대로 적용했다. 제외 조건에서 별도 최적화하지 않았다. HistGB 내부 조기 종료는 껐으며 학습 구간만으로 학습했다.</p>',
      table(choices), table(progress),
      '<h2>14. 월별·전체 비교</h2><p>반복 불만 고객 포함:</p>',table(monthly_tables['included']),
      '<p>같은 설정의 반복 불만 고객 제외:</p>',table(monthly_tables['excluded_training_known']),
      '<img src="figures/monthly_additional_hits.png">',table(totals_display),
      '<img src="figures/exclusion_comparison.png">',
      '<p>신뢰구간은 고유 고객 단위 재표집 2,000회로 월별 반복 관측을 묶어 계산했다. 고정된 5개 기준일의 고객 표본 불확실성이며 미래 시기 변화까지 반영하지는 않는다. 같은 검증 자료에서 피처·모델·설정을 선택했으므로 선택 편향이 반영되지 않은 탐색적 구간이다. 독립적인 개선 입증으로 해석하지 않는다. 고유 이탈 고객 추가 수는 각 고객의 여러 달 선정을 한 번으로 센 보조 지표이며, 실제 반복 연락 금지 정책을 시뮬레이션한 결과는 아니다.</p>',
      '<h2>검증 오류 집단 분석</h2>',table(errors[(errors.family==family)&(errors.scenario=='included')]),
      '<p>전체 고객 중 상위 20% 선정 결과를 집단별로 나누었다. 집단마다 다시 20%를 뽑은 결과가 아니다. 최근성 구간과 구매주기 구간은 서로 겹치므로 두 종류의 행을 모두 더하면 안 된다.</p>',
      '<h2>검증·범위</h2>',table(pd.DataFrame(checks)),
      f'<p>저장된 학습 실행 기록 {manifest["predictive_fit_count"]}건. 테스트 자료는 읽거나 평가하지 않았고, 학습·검증을 합쳐 재학습하지 않았다. 저장된 모델은 이번 검증용 후보이며 최종 확정 모델이 아니다. 반복 불만 고객 제외 목록은 2022-05-08까지의 기록으로 고정한 민감도 분석이다.</p>',
      '<h2>공동 판단을 위한 다음 선택</h2>',
      '<p>검증 개선 폭과 월별 일관성이 실무상 충분한지 먼저 판단해야 한다. 15단계로 진행한다면 모델·피처·설정을 확정한 뒤 테스트 절차를 별도 합의한다. 부족하다면 2단계로 돌아가 무불만 전용 학습, 오류 집단·구매주기 분석, 시기 변화 대응 중 다음 실험을 선택한다. 이번 실행은 여기에서 멈췄다.</p>',
      '<h2>자료의 해석 한계</h2><ul>'+''.join(f'<li>{html.escape(x)}</li>' for x in manifest['limitations'])+'</ul>',
      '<p><a href="../steps_01_07/분석결과_1-7단계.html">1~7단계 보고서</a> · <a href="tables/stage14_monthly_top20_comparison.csv">모든 모델 월별 결과</a> · <a href="tables/stage14_total_top20_comparison.csv">전체 결과</a> · <a href="tables/feature_change_effect_same_parameters.csv">동일 설정 피처 비교</a> · <a href="tables/stage12_feature_decision_ledger.csv">피처 결정 근거</a></p>']
    doc='<!doctype html><html lang="ko"><meta charset="utf-8"><title>'+title+'</title><style>body{max-width:1250px;margin:32px auto;padding:0 24px;font:15px/1.65 "Malgun Gothic",sans-serif;color:#172b3a}h1{font-size:27px}h2{margin-top:36px;font-size:21px}table{border-collapse:collapse;display:block;overflow:auto;margin:18px 0;font-size:12px}th,td{border-bottom:1px solid #dbe3e8;padding:8px;text-align:left;white-space:nowrap}th{background:#eaf2f6}img{max-width:100%;display:block;margin:24px 0}</style>'+''.join(parts)+'</html>'
    (ROOT/'분석결과_8-14단계.html').write_text(doc,encoding='utf-8')
    print(total[['family','scenario','variant','hits','delta_hits_vs_recency','AP','cluster_bootstrap_95_low','cluster_bootstrap_95_high']].to_string(index=False))
    print(winning_months.to_string(index=False))
    print('Report and verification complete:',len(checks),'checks; no test evaluation.')


if __name__=='__main__':
    main()
