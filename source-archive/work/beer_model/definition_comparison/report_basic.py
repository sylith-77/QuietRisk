"""Verify and present the authorized 12-fit definition comparison only."""
from pathlib import Path
import json
import html
import hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import joblib
import run_basic as run

ROOT=Path(__file__).resolve().parent


def table(df):
    return df.to_html(index=False,border=0,float_format=lambda x:f'{x:,.4f}')


def main():
    total=pd.read_csv(ROOT/'tables/basic_model_total_comparison.csv')
    monthly=pd.read_csv(ROOT/'tables/basic_model_monthly_comparison.csv')
    baseline=pd.read_csv(ROOT/'tables/recency_baseline_total.csv')
    bm=pd.read_csv(ROOT/'tables/recency_baseline_monthly.csv')
    cohorts=pd.read_csv(ROOT/'tables/cohort_and_target_summary.csv')
    cycles=pd.read_csv(ROOT/'tables/training_purchase_interval_diagnostics.csv')
    returns=pd.read_csv(ROOT/'tables/training_mature_event_return_diagnostics.csv')
    frame=pd.read_csv(ROOT/'prepared/common_snapshots_train_validation.csv.gz',dtype={'Customer_ID':str},
                      parse_dates=['prediction_date','outcome_start','outcome_end','event_D90','event_D180'])
    data,val=run.matrices(frame)
    old_checks=pd.read_csv(ROOT/'tables/verification_checks.csv',keep_default_na=False)
    checks=[]
    def check(name,ok):
        assert ok,name
        checks.append({'check':name,'passed':bool(ok),'detail':''})
    # Direct per-purchase scanning independently verifies generic event labels.
    p=pd.read_csv(run.SOURCE/'beer_purchases.csv',dtype={'Customer_ID':str})
    p=p[p.Customer_ID.str.fullmatch(r'\d+')].copy()
    p['date']=pd.to_datetime(p.Date,format='%m/%d/%Y')
    arrays={cid:np.sort(g.date.unique()) for cid,g in p.groupby('Customer_ID')}
    sample=frame.sample(n=min(500,len(frame)),random_state=run.SEED)
    for duration in [90,180]:
        direct=[]
        for row in sample.itertuples():
            dates=arrays[row.Customer_ID]
            event=dates+np.timedelta64(duration,'D')
            nextdate=np.concatenate([dates[1:],np.array([np.datetime64('2100-01-01')])])
            t=np.datetime64(row.prediction_date)
            direct.append(bool(((event>t)&(event<=t+np.timedelta64(180,'D'))&(nextdate>event)).any()))
        check(f'D{duration} independently scanned labels match 500 sampled snapshots',
              np.array_equal(np.array(direct,dtype=int),sample[f'y_D{duration}'].to_numpy()))
    # Quantify labels that are missed by looking only at the spell in progress.
    next_days=[]
    for row in val.itertuples():
        dates=arrays[row.Customer_ID]
        at=np.searchsorted(dates,np.datetime64(row.prediction_date),side='right')
        next_days.append(dates[at] if at<len(dates) else np.datetime64('2100-01-01'))
    current_event=(val.prediction_date-pd.to_timedelta(val.recency_days,unit='D')+pd.Timedelta(days=90)).to_numpy()
    current_positive=np.array(next_days)>current_event
    added_future_gap=int(((val.y_D90.to_numpy()==1)&~current_positive).sum())
    check('Current-spell D90 positives are subset of full H180 event labels',
          (current_positive<=val.y_D90.to_numpy()).all())
    check('D180 positives subset of D90 on shared eligible validation cohort',val.y_D180.le(val.y_D90).all())
    for r in total.itertuples():
        key=f'D{r.D}_{r.regime}_{r.family}'
        artifact=joblib.load(ROOT/'models'/f'{key}.joblib')
        kind='LR' if r.family=='LR' else 'tree'
        with threadpool_limits(limits=4):
            predicted=artifact['model'].predict_proba(data[r.regime]['validation_'+kind])[:,1]
        saved=np.load(ROOT/'scores'/f'{key}.npz')
        check(key+' saved estimator reproduces scores',np.allclose(predicted,saved['scores'],atol=1e-12))
        sub=monthly[(monthly.D==r.D)&(monthly.regime==r.regime)&(monthly.family==r.family)]
        check(key+' monthly hits and deltas reconcile',int(sub.hits.sum())==r.hits and int(sub.delta_hits.sum())==r.delta_hits)
        check(key+' primary unique metric verified',
              int(val.loc[saved['selected']&(val[f'y_D{r.D}'].to_numpy()==1),'Customer_ID'].nunique())==r.unique_hit_customers)
        check(key+' same labels evaluation cohort and fixed budgets',sub.n.sum()==len(val) and sub.selected.sum()==r.selected)
    names=tuple(data['all_customers']['names'])
    check('Both regimes use the same 30 feature names',names==tuple(data['quiet_only']['names']) and len(names)==30)
    all_checks=pd.concat([old_checks,pd.DataFrame(checks)],ignore_index=True)
    run.csv(all_checks,'verification_checks.csv')
    primary=total.sort_values(['D','delta_unique_hit_customers','delta_hits','worst_month_delta','AP'],
                             ascending=[False,False,False,False,False]).copy()
    best=primary.groupby('D',sort=False).head(1)
    run.csv(primary,'primary_unique_customer_ranking.csv')
    run.csv(best,'best_basic_model_per_definition.csv')
    # Monthly compact tables for both training regimes, all models.
    wide_tables={}
    for duration in [180,90]:
        for regime in ['all_customers','quiet_only']:
            wide=bm[bm.D.eq(duration)][['prediction_date','n','positive_rows','selected','hits']].rename(columns={'hits':'recency_hits'})
            for family in ['LR','HistGB','RF']:
                sub=monthly[(monthly.D==duration)&(monthly.regime==regime)&(monthly.family==family)]
                wide=wide.merge(sub[['prediction_date','hits','delta_hits']].rename(columns={'hits':family+'_hits','delta_hits':family+'_delta'}),on='prediction_date')
            wide_tables[(duration,regime)]=wide
            run.csv(wide,f'monthly_D{duration}_{regime}.csv')
    # Figures with explicit numeric annotations.
    fig,axes=run.prep.plt.subplots(1,2,figsize=(14,5))
    for ax,duration in zip(axes,[180,90]):
        for i,regime in enumerate(['all_customers','quiet_only']):
            sub=total[(total.D==duration)&(total.regime==regime)].set_index('family').loc[['LR','HistGB','RF']]
            bars=ax.bar(np.arange(3)+(i-.5)*.35,sub.delta_unique_hit_customers,width=.35,
                        label='전체 학습' if i==0 else '무불만 전용 학습')
            ax.bar_label(bars,fmt='%+d',fontsize=9,padding=3)
        ax.axhline(0,color='#555',linewidth=.8)
        ax.set_xticks(np.arange(3),['LR','HistGB','RF'])
        ax.set_title(f'D{duration}/H180: 고유 고객 순증')
        ax.set_ylabel('최근 구매일 규칙 대비 고유 이탈 고객 차이')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT/'figures/unique_customer_gain.png',dpi=150,bbox_inches='tight')
    run.prep.plt.close(fig)
    fig,axes=run.prep.plt.subplots(1,2,figsize=(14,5))
    for ax,duration in zip(axes,[180,90]):
        for i,regime in enumerate(['all_customers','quiet_only']):
            sub=total[(total.D==duration)&(total.regime==regime)].set_index('family').loc[['LR','HistGB','RF']]
            bars=ax.bar(np.arange(3)+(i-.5)*.35,sub.delta_hits,width=.35,
                        label='전체 학습' if i==0 else '무불만 전용 학습')
            ax.bar_label(bars,fmt='%+d',fontsize=9,padding=3)
        ax.axhline(0,color='#555',linewidth=.8)
        ax.set_xticks(np.arange(3),['LR','HistGB','RF'])
        ax.set_title(f'D{duration}/H180: 월별 적중 합계 순증')
        ax.set_ylabel('최근 구매일 규칙 대비 추가 적중 건수')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT/'figures/snapshot_hit_gain.png',dpi=150,bbox_inches='tight')
    run.prep.plt.close(fig)
    settings=json.loads((ROOT/'execution_settings.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'run_manifest.json').read_text(encoding='utf-8'))
    manifest['verification_checks_passed']=len(all_checks)
    manifest['D90_validation_positives_from_later_gap_not_current_spell']=added_future_gap
    manifest['script_sha256']={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['run_basic.py','report_basic.py']}
    run.dump(ROOT/'run_manifest.json',manifest)
    title='90일·180일 이탈 정의: 공통 고객 진단과 기본 모델 12회 비교'
    displayed=['D','regime','family','hits','delta_hits','unique_hit_customers','delta_unique_hit_customers',
               'model_only_unique_hit_customers','recency_only_unique_hit_customers','precision','recall','Lift','AP','ROC_AUC']
    sections=[f'<h1>{title}</h1>',
      '<p>학습·검증 모두 기준일 최근 구매 경과일 90일 미만인 공통 집단으로 제한했다. D180/H180과 D90/H180에서 전체 고객·무불만 전용 학습 × LR·HistGB·RF를 기본 설정으로 12회 비교했다. 튜닝·테스트 평가·이탈 정의 확정은 수행하지 않았다.</p>',
      '<p><strong>주 지표에서는 12개 기본 모델 모두 최근 구매일 규칙보다 낮았다.</strong> D180의 모델 중 선두인 무불만 전용 LR은 고유 이탈 고객 688명으로 규칙 882명보다 194명 적었다. D90의 모델 중 선두인 무불만 전용 HistGB는 1,479명으로 규칙 1,663명보다 184명 적었다. 월별 적중 합계 증가는 고유 고객 발굴 개선으로 이어지지 않았다. 현재는 어떤 기본 모델도 규칙 대체 근거가 없다.</p>',
      '<h2>공통 고객과 시간순 분할</h2>',table(cohorts),
      '<p>기존 기준일과 구간 사이 제외 기간을 유지했다. 학습 마지막 기준일은 2022-05-08, 정답 관측 종료는 2022-11-04이며 검증은 2022-11-08부터 시작한다. 검증 마지막 기준일은 2023-03-08, 정답 관측 종료는 2023-09-04이다. 테스트 기준일 자료는 생성·평가하지 않았다. 고객 수 제한으로 표본 수가 바뀌었으며 이전 recency&lt;180 결과와 직접 비교할 수 없다.</p>',
      '<h2>구매 간격·재진입 진단</h2>',table(cycles),table(returns),
      '<p>구매 간격은 실제 관측된 재구매 간격이며 정상 구매주기라고 확인된 값이 아니다. 고객별 중앙값은 고객마다 한 표를 주고, 전체 간격 분포는 구매가 잦은 고객의 영향도 받는다. 재진입 진단은 공통 학습 고객에 대해 검증 시작 전까지 90일 추적이 완료된 사건만 사용했다. D90과 D180의 사건 집합은 서로 다르다. 사건 이후 재구매는 이탈 정답 오류가 아니라 재진입으로 유지했다.</p>',
      '<h2>정답 생성과 정의 해석</h2>',
      f'<p>D90/H180은 기준일 이후 새로 시작한 미구매 구간도 포함한다. 무불만 검증 집단에서 현재 진행 중인 구간만 확인하면 놓치는 D90 양성은 {added_future_gap:,}건이었다. 모든 구매 간격에서 사건일을 만들고 (T,T+180]에 하나라도 있으면 양성으로 처리했다. 마지막 구매일+D에 구매가 있으면 사건으로 세지 않고, 그보다 늦으면 사건 이후 재진입으로 처리했다.</p>',
      '<p>90일 정의는 더 많은 고객에게 양성 정답을 부여한다. 정밀도·AP가 높아졌다는 이유만으로 더 적절한 사업 정의라고 판단할 수 없다. 해당 정의의 최근 구매일 규칙과 비교한 개선, 대상 규모와 재진입 양상을 함께 봐야 한다.</p>',
      '<h2>고유 이탈 고객 순증 — 주 평가 지표</h2>',table(baseline),table(total[displayed]),
      '<img src="figures/unique_customer_gain.png">',
      '<p>고유 적중 고객은 여러 월에서 적중해도 고객당 한 번만 센다. 순증은 모델의 고유 적중 고객 수 − 규칙의 고유 적중 고객 수이다. 모델만 찾은 고객과 규칙만 찾은 고객을 함께 표시했다. 음수면 합의한 주 지표에서 규칙보다 못한 결과다. 월별 선정은 계속 동일한 20%이며 이미 선정한 고객의 다음 월 선정을 금지하는 정책을 추가하지 않았다.</p>',
      '<h2>월별 적중 — 같은 선정 인원</h2>','<img src="figures/snapshot_hit_gain.png">']
    for duration in [180,90]:
        for regime in ['all_customers','quiet_only']:
            label='전체 고객 학습' if regime=='all_customers' else '무불만 전용 학습'
            sections += [f'<h3>D{duration}/H180 · {label}</h3>',table(wide_tables[(duration,regime)])]
    sections += ['<h2>각 정의의 주 지표 선두 기본 모델</h2>',table(best[displayed]),
      '<p>이는 세 모델·두 학습 대상 사이의 비교다. 주 지표가 음수인 모델을 규칙보다 우수한 모델로 채택하지 않는다. 정답 정의별 성능 차이는 서로 다른 양성 집합·발생률에 대한 결과이므로 서로 직접적인 우열을 의미하지 않는다.</p>',
      '<h2>고정 설정과 검증</h2>',
      '<p>기본 설정: LR C=1, L2·표준화·최대 반복 3000. HistGB 학습률 0.05, 최대 잎 15, 최소 잎 표본 50, L2=1, 300회, 내부 조기 종료 없음. RF 400개 트리, 깊이 제한 없음, 최소 잎 표본 30, 피처 비율 0.5. 모든 난수 시드 20261029. 이전 튜닝 선두 설정을 가져오지 않았다. 각 학습 대상에서만 전처리·고객 가중치를 재계산하고 두 정의에 같은 X를 사용했다. 무불만 전용에서 불만 기록 여부는 상수지만 통제된 30개 비교를 위해 유지했다.</p>',
      table(all_checks),
      '<h2>다음 공동 결정</h2><p>여기서 멈춘다. 90일과 180일 중 본 튜닝에 사용할 정의를 사업상 구매주기와 대상 규모를 고려해 함께 결정한다. 모델의 높은 절대 적중률만으로 정답 정의를 선택하지 않는다. 기본 모델들이 고유 고객 순증을 개선하지 못했다면, 정의 선택과 별도로 중복 접촉·고객별 선정 정책을 논의할 필요가 있다. 이번 실행에서 해당 정책을 임의로 변경하지 않았다.</p>',
      '<h2>한계</h2><ul>'+''.join(f'<li>{html.escape(s)}</li>' for s in manifest['limitations'])+'</ul>',
      '<p><a href="tables/basic_model_total_comparison.csv">전체 비교 CSV</a> · <a href="tables/basic_model_monthly_comparison.csv">월별 비교 CSV</a> · <a href="tables/training_mature_event_return_diagnostics.csv">재진입 진단 CSV</a></p>']
    document='<!doctype html><html lang="ko"><meta charset="utf-8"><title>'+title+'</title><style>body{max-width:1300px;margin:32px auto;padding:0 24px;font:15px/1.65 "Malgun Gothic",sans-serif;color:#172b3a}h1{font-size:26px}h2{margin-top:36px;font-size:21px}table{border-collapse:collapse;display:block;overflow:auto;margin:18px 0;font-size:12px}th,td{border-bottom:1px solid #dbe3e8;padding:8px;text-align:left;white-space:nowrap}th{background:#eaf2f6}img{max-width:100%;display:block;margin:24px 0}</style>'+''.join(sections)+'</html>'
    (ROOT/'진단과_기본모델_12회_비교.html').write_text(document,encoding='utf-8')
    print(total[displayed].to_string(index=False))
    print('Report ready; definition not finalized, no tuning or test evaluation.')


if __name__=='__main__':
    main()
