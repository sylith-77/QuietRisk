"""Presentation and independent checks for policy-only comparison; no training."""
from pathlib import Path
import ast
import hashlib
import json
import html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'definition_comparison'
font=Path('C:/Windows/Fonts/malgun.ttf')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams['axes.unicode_minus']=False


def table(df):
    return df.to_html(index=False,border=0,float_format=lambda x:f'{x:,.3f}')


def main():
    total=pd.read_csv(ROOT/'tables/strategy_totals.csv')
    comp=pd.read_csv(ROOT/'tables/model_vs_same_policy_rule.csv')
    monthly=pd.read_csv(ROOT/'tables/model_vs_rule_monthly.csv')
    strategies=pd.read_csv(ROOT/'tables/strategy_monthly.csv')
    manifest=json.loads((ROOT/'run_manifest.json').read_text(encoding='utf-8'))
    checks=pd.read_csv(ROOT/'tables/verification_checks.csv',keep_default_na=False).to_dict('records')
    def check(name,ok,detail=''):
        assert ok,name
        checks.append({'check':name,'passed':bool(ok),'detail':detail})
    # Verify score files are unchanged and no fitting/prediction methods in replay.
    check('Twelve source scores unchanged',all(hashlib.sha256((SOURCE/'scores'/n).read_bytes()).hexdigest()==h
          for n,h in manifest['score_sha256'].items()))
    code=ast.parse((ROOT/'evaluate.py').read_text(encoding='utf-8'))
    calls={n.func.attr for n in ast.walk(code) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
    check('No predictive fit/predict call in policy replay',not calls&{'fit','fit_transform','predict','predict_proba','partial_fit'})
    check('All comparisons use identical monthly budgets',
          all(g.selected.nunique()==1 for _,g in strategies.groupby('prediction_date')) and total.selected.eq(1823).all())
    check('No repeat under cooldown for every model and rule',
          total.loc[total.policy.eq('cooldown180'),'duplicate_slots'].eq(0).all())
    # Replay the existing repeat-allowed selections: first four months must exactly
    # match cached original top20 and final month be a prefix/subset after quota cut.
    source_frame=pd.read_csv(SOURCE/'prepared/common_snapshots_train_validation.csv.gz',
        usecols=['Customer_ID','prediction_date','split','has_record_before_cutoff'],dtype={'Customer_ID':str})
    rows=source_frame[source_frame.split.eq('validation')&source_frame.has_record_before_cutoff.eq(0)].reset_index(drop=True)
    for r in comp[comp.policy.eq('repeat_allowed')].itertuples():
        key=f'D{r.D}_{r.method}'
        oldmask=np.load(SOURCE/'scores'/f'{key}.npz')['selected']
        selected=pd.read_csv(ROOT/'selections'/f'{key}_repeat_allowed.csv.gz',dtype={'Customer_ID':str})
        old=set(zip(rows.loc[oldmask,'prediction_date'],rows.loc[oldmask,'Customer_ID']))
        new=set(zip(selected.prediction_date,selected.Customer_ID))
        check(key+' repeat policy is subset of original cached top20',new<=old)
        for date in sorted(rows.prediction_date.unique())[:4]:
            check(key+' unchanged early-month selection '+date,
                  {k for k in old if k[0]==date}=={k for k in new if k[0]==date})
    # First month is the same with/without cooldown because history starts empty.
    for r in comp[comp.policy.eq('cooldown180')].itertuples():
        a=pd.read_csv(ROOT/'selections'/f'D{r.D}_{r.method}_cooldown180.csv.gz',dtype={'Customer_ID':str})
        b=pd.read_csv(ROOT/'selections'/f'D{r.D}_{r.method}_repeat_allowed.csv.gz',dtype={'Customer_ID':str})
        first=a.prediction_date.min()
        check(f'D{r.D} {r.method} identical initial selection under both policies',
              set(a.loc[a.prediction_date.eq(first),'Customer_ID'])==set(b.loc[b.prediction_date.eq(first),'Customer_ID']))
    pd.DataFrame(checks).to_csv(ROOT/'tables/verification_checks.csv',index=False,encoding='utf-8-sig')
    manifest['verification_checks_passed']=len(checks)
    manifest['script_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['evaluate.py','report.py']}
    (ROOT/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    cooldown=comp[comp.policy.eq('cooldown180')].copy()
    lead_cols=['D','regime','family','first_selection_lead_median','rule_first_selection_lead_median',
               'matched_events','median_extra_lead_days','mean_extra_lead_days','model_earlier_events','same_day_events','model_later_events']
    cooldown[lead_cols].to_csv(ROOT/'tables/lead_time_summary.csv',index=False,encoding='utf-8-sig')
    wide={}
    for duration in [180,90]:
        for regime in ['all_customers','quiet_only']:
            rule=strategies[(strategies.D==duration)&(strategies.method=='Recency')&strategies.policy.eq('cooldown180')]
            w=rule[['prediction_date','selected','hits']].rename(columns={'hits':'Recency_hits'})
            for family in ['LR','HistGB','RF']:
                sub=monthly[(monthly.D==duration)&monthly.method.eq(regime+'_'+family)&monthly.policy.eq('cooldown180')]
                w=w.merge(sub[['prediction_date','hits','delta_hits']],on='prediction_date')
                w=w.rename(columns={'hits':family+'_hits','delta_hits':family+'_delta'})
            wide[(duration,regime)]=w
            w.to_csv(ROOT/f'tables/monthly_D{duration}_{regime}_cooldown.csv',index=False,encoding='utf-8-sig')
    # Four-arm causal accounting of observed policies, not causal intervention effect.
    main=total[total.D.eq(180)&total.method.isin(['Recency','quiet_only_LR'])][
        ['method','policy','selected','unique_selected_customers','hits','unique_hit_customers','duplicate_slots',
         'precision','first_selection_lead_median','first_selection_no_event_withinH']]
    main.to_csv(ROOT/'tables/main_four_arm_comparison.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,d in zip(axes,[180,90]):
        for i,regime in enumerate(['all_customers','quiet_only']):
            q=cooldown[(cooldown.D==d)&cooldown.regime.eq(regime)].set_index('family').loc[['LR','HistGB','RF']]
            bars=ax.bar(np.arange(3)+(i-.5)*.35,q.delta_unique_hit_customers,width=.35,
                        label='전체 고객 학습' if i==0 else '무불만 전용 학습')
            ax.bar_label(bars,fmt='%+d',padding=3)
        ax.axhline(0,color='#555',linewidth=.8)
        ax.set_xticks(np.arange(3),['LR','HistGB','RF'])
        ax.set_title(f'D{d}/H180 — 양쪽 모두 180일 재선정 제한')
        ax.set_ylabel('같은 정책의 Recency 대비 고유 이탈 고객 순증')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT/'figures/unique_gain_same_policy.png',dpi=150,bbox_inches='tight')
    plt.close(fig)
    labels=['규칙·반복 허용','모델·반복 허용','규칙·180일 제한','모델·180일 제한']
    order=[('Recency','repeat_allowed'),('quiet_only_LR','repeat_allowed'),
           ('Recency','cooldown180'),('quiet_only_LR','cooldown180')]
    records=[total[(total.D==180)&total.method.eq(m)&total.policy.eq(p)].iloc[0] for m,p in order]
    fig,ax=plt.subplots(figsize=(11,5))
    x=np.arange(4)
    for offset,col,label in [(-.18,'hits','월별 적중 합계'),(.18,'unique_hit_customers','고유 적중 고객')]:
        bars=ax.bar(x+offset,[r[col] for r in records],width=.36,label=label)
        ax.bar_label(bars,fmt='%d',padding=3)
    ax.set_xticks(x,labels)
    ax.set(ylabel='적중 건수 / 고유 고객 수',title='D180/H180 · 무불만 LR — 같은 예산 1,823건')
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'figures/four_arm_comparison.png',dpi=150,bbox_inches='tight')
    plt.close(fig)
    columns=['D','regime','family','unique_hit_customers','rule_unique_hit_customers','delta_unique_hit_customers',
             'model_only_unique_hit_customers','rule_only_unique_hit_customers','duplicate_slots_reduced_vs_own_repeat',
             'worst_month_delta','months_better','months_worse']
    title='반복 선정 정책 검증 — 기존 기본 모델 12개, 새 학습 없음'
    blocks=[f'<h1>{title}</h1>',
      '<p>사용자의 최신 선택에 따라 기존 공통 고객 집단에서 월별 378·391·370·370·314명, 총 1,823건을 동일하게 선정했다. 주 분석 D180/H180, 보조 D90/H180이며 모델별·규칙별로 자기 선정 이력을 관리했다. 2,693건은 이번 분석에 사용하지 않았다.</p>',
      '<p><strong>D180 주 분석에서 무불만 LR은 같은 재선정 제한 규칙보다 고유 이탈 고객 27명을 더 찾았다(887명 대 860명).</strong> 무불만 RF도 +26명으로 비슷했다. 같은 실제 이탈 사건을 양쪽이 찾은 경우 LR은 중앙값 28일 먼저 선정했다. 다만 LR은 5개월 중 1개월에 규칙보다 21명을 덜 찾았고, 반복 사용한 검증 자료의 결과이므로 독립적인 성능 확인으로 볼 수 없다.</p>',
      '<h2>비교 범위와 공정성</h2>',
      '<p>기존 모델이 학습·평가된 구매 경과일 90일 미만 공통 고객을 유지했다. 무불만 검증 9,358건·고유 3,027명이다. 월별 예산은 점수·정답을 보지 않고 고정했다. 같은 예산으로 반복 허용 조건도 다시 계산했으므로 앞선 1,874건 예산 결과와 직접 비교하지 않는다. Recency와 모델 모두 선정한 고객 전원에게 180일 제한을 적용하고, 검증 첫날의 이력은 비어 있다. 정답·사건일은 선정이 끝난 뒤 평가에만 사용했다.</p>',
      '<h2>1. 주 비교: 양쪽 모두 180일 재선정 제한</h2>',table(cooldown[columns]),
      '<img src="figures/unique_gain_same_policy.png">',
      '<p>이번 5개월은 180일보다 짧아 제한 적용 시 고객당 한 번만 선정된다. 따라서 이 조건의 월별 적중 합계와 고유 적중 고객 수는 같다. 모델만 발견한 고객 − 규칙만 발견한 고객 = 고유 고객 순증이다. 고객이 두 방법에서 서로 다른 월에 선정되면 당시 H180 내 사건 발생 여부로 적중을 평가한다.</p>',
      '<h2>2. 정책 효과와 모델 효과 분리</h2>',table(main),
      '<img src="figures/four_arm_comparison.png">',
      '<p>LR의 고유 적중은 반복 허용 666명에서 제한 적용 887명으로 221명 늘었다. 이것은 모델 점수가 좋아진 것이 아니라 선정 정책 변경 효과다. 정책까지 같게 맞춘 규칙 860명과 비교한 +27명이 모델의 추가 가치다. 규칙의 반복 선정 107건, LR의 반복 선정 678건은 각각 0건으로 줄었다. 두 방법 모두 총 선정 예산은 1,823건으로 같다.</p>',
      '<h2>3. 월별 적중</h2>']
    for duration in [180,90]:
        for regime in ['all_customers','quiet_only']:
            blocks += [f'<h3>D{duration}/H180 · '+('전체 고객 학습' if regime=='all_customers' else '무불만 전용 학습')+'</h3>',table(wide[(duration,regime)])]
    blocks += ['<h2>4. 반복 선정 감소량</h2>',
       table(total[['D','method','policy','selected','unique_selected_customers','duplicate_slots','repeated_customers']]),
       '<p>반복 선정량은 이탈 여부와 무관하게 총 선정 횟수 − 고유 선정 고객 수로 계산했다. 양성 고객만 제외하거나 실제 사건 발생 후에만 제외하는 방식은 사용하지 않았다.</p>',
       '<h2>5. 최초 위험 선정부터 실제 사건까지의 기간</h2>',table(cooldown[lead_cols]),
       '<p>first_selection_lead는 고객이 처음 예산 내 위험 대상으로 선정된 날짜부터 그 이후 H180 내 첫 실제 미구매 사건까지의 일수다. 첫 선정 후 H180 내 사건이 없는 고객은 미발생으로 별도 집계하며 0일로 대체하지 않는다. 위 표는 해당 기간에 사건이 관측된 최초 선정 적중 고객의 중앙값이다. 재선정 제한 조건에서는 적중 고객의 최초 선정과 최초 유효 적중 선정이 같다.</p>',
       '<p>서로 다른 고객 집합의 중앙값 비교는 구성 차이가 있다. 이를 분리하기 위해 같은 고객·같은 사건일을 양쪽이 모두 예측한 경우도 짝지어 비교했다. D180 무불만 LR은 동일 사건 617건 중 325건을 먼저, 292건을 같은 날 선정했으며 더 늦은 건은 없었다. 짝지은 선행 기간 차이 중앙값은 +28일, 평균은 약 +21.7일이다. D90 무불만 HistGB는 전체 최초 선정 선행 기간 중앙값이 21일 대 규칙 14일이지만, 같은 사건을 짝지은 차이의 중앙값은 0일이므로 보편적으로 7일 빨라졌다고 해석하지 않는다.</p>',
       '<h2>6. 머신러닝의 추가 가치 판단</h2>',
       '<p>이번 주 분석의 추가 가치는 소폭의 고유 고객 순증(+27명, 규칙 대비 약 3.14%)과 일부 공통 이탈 사건의 조기 선정이다. 규칙만 찾은 243명을 모델이 놓쳤다는 교환 관계도 있다. 월별 성능은 일정하지 않았고 무불만 LR과 RF는 1명 차이에 불과해 LR의 확정적 우위를 주장할 수 없다. 실제 접촉이 이탈을 예방하는 효과는 이 관측 데이터 재생으로 확인하지 못한다.</p>',
       '<h2>검증과 중단 지점</h2>',table(pd.DataFrame(checks)),
       '<p>추가 학습 0회, 튜닝 없음, 테스트 평가 없음. 기존 점수 해시 보존·동일 예산·독립적인 점수 전용 선정 재현·반복 0건·이벤트 선행 기간·집계 일치를 확인했다. 요청한 1~2단계에서 멈추고, 본 튜닝 범위는 사용자 확인 후 결정한다.</p>',
       '<h2>본 튜닝 전 고려 사항</h2>',
       '<p>현재 검증 자료는 이미 여러 실험에 사용됐다. 이 결과에 맞춰 후보·정책을 계속 넓히면 검증 과적합 위험이 커진다. 다음 튜닝은 학습 구간 내부의 정답 관측 기간을 분리한 시간순 폴드에서 후보를 고르고, 현재 검증은 제한된 최종 후보 비교로 사용하는 안을 우선 논의해야 한다. 이미 본 검증 자료를 새 독립 검증처럼 표현하지 않는다. 최종 테스트는 모델·정책·범위가 확정된 뒤 별도 승인한 마지막 평가에만 사용한다.</p>',
       '<h2>한계</h2><ul>'+''.join(f'<li>{html.escape(s)}</li>' for s in manifest['limits'])+'</ul>',
       '<p><a href="tables/model_vs_same_policy_rule.csv">모든 모델·정책 비교 CSV</a> · <a href="tables/model_vs_rule_monthly.csv">월별 비교 CSV</a> · <a href="tables/lead_time_summary.csv">선행 기간 CSV</a> · <a href="tables/same_event_paired_lead_times.csv">동일 사건의 짝지은 선정일 CSV</a></p>']
    document='<!doctype html><html lang="ko"><meta charset="utf-8"><title>'+title+'</title><style>body{max-width:1300px;margin:32px auto;padding:0 24px;font:15px/1.65 "Malgun Gothic",sans-serif;color:#172b3a}h1{font-size:26px}h2{margin-top:36px;font-size:21px}table{border-collapse:collapse;display:block;overflow:auto;margin:18px 0;font-size:12px}th,td{border-bottom:1px solid #dbe3e8;padding:8px;text-align:left;white-space:nowrap}th{background:#eaf2f6}img{max-width:100%;display:block;margin:24px 0}</style>'+''.join(blocks)+'</html>'
    (ROOT/'반복선정정책_1-2단계_결과.html').write_text(document,encoding='utf-8')
    print(wide[(180,'quiet_only')].to_string(index=False))
    print(main.to_string(index=False))
    print('Report ready. Checks:',len(checks),'new fits: 0; tuning: none; test: none.')


if __name__=='__main__':
    main()
