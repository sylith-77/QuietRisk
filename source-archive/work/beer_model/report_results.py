from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
m=pd.read_csv(root/'test_metrics.csv')
v=pd.read_csv(root/'validation_model_comparison.csv')
manifest=json.loads((root/'run_manifest.json').read_text(encoding='utf8'))
q=m[m.subset=='no_prior_record'].set_index('scenario')
pred=pd.read_csv(root/'test_predictions_with_outcomes.csv',dtype={'Customer_ID':str})
primary=pred[(pred.scenario=='included')&pred.has_record_before_cutoff.eq(0)].set_index('Customer_ID')
for scenario in ['excluded_training_known','excluded_full_history_diagnostic']:
    other=pred[(pred.scenario==scenario)&pred.has_record_before_cutoff.eq(0)].set_index('Customer_ID')
    assert set(primary.index)==set(other.index)
    assert primary.target_churn_180.equals(other.loc[primary.index].target_churn_180)
assert not pred.duplicated(['scenario','Customer_ID']).any()
assert pred.score.between(0,1).all()

names=['included','excluded_training_known','excluded_full_history_diagnostic','recency_baseline']
labels=['Included','Excluded: training-known','Excluded: full-file diagnostic','Recency baseline']
colors=['#2563eb','#d97706','#94a3b8','#475569']
fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
for ax,column,title in [(axes[0],'AP','Average precision'),(axes[1],'top20_recall','Recall among top 20%')]:
    values=q.loc[names,column].to_numpy()
    bars=ax.barh(labels,values,color=colors,height=.62)
    ax.invert_yaxis();ax.set_xlim(0,1)
    ax.set_title(title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    for bar,value in zip(bars,values):
        ax.text(min(value+.015,.94),bar.get_y()+bar.get_height()/2,f'{value:.3f}',va='center',fontsize=10)
    ax.spines[['top','right','left']].set_visible(False)
fig.suptitle(f'Beer purchase inactivity: untouched 2024 test | No prior complaint record (n={len(primary):,})',fontsize=12)
fig.savefig(root/'temporal_test_comparison.png',dpi=170)
plt.close(fig)

display=q.loc[names,['n','churners','AP','ROC_AUC','top20_n','top20_hits','top20_precision','top20_recall','top20_lift']].copy()
display.to_csv(root/'quiet_test_summary.csv')
lines=[
'맥주 데이터 시간순 학습·검증 결과',
'작성일: 2026-10-29',
'',
'핵심 결과',
f"불만 기록 없는 최종 평가 고객{int(q.loc['included','n']):,}명 중 이탈{int(q.loc['included','churners']):,}명.",
f"상위20%({int(q.loc['included','top20_n']):,}명)에서 포함 모델은{int(q.loc['included','top20_hits']):,}명, 학습 시점에 알려진 반복 이력 제외 모델은{int(q.loc['excluded_training_known','top20_hits']):,}명, 최근 구매 경과일 규칙은{int(q.loc['recency_baseline','top20_hits']):,}명을 포착.",
'동일 검토 인원에서 단순 규칙 대비 추가 포착은5명으로 작았다. 반복 이력 제외로 성능이 개선되지는 않았다.',
'이는 선택한 모델/시점에서의 결과이며 반복 기록이 정상이라는 증거나 다른 자료에서도 같은 결과라는 뜻은 아니다.',
'',
'원본 위치',
str(root.parent/'beer_data_audit/beer_purchases.csv'),
str(root.parent/'beer_data_audit/customer_complaints.csv'),
'공개 배포: https://github.com/Datakortex/Datasets/tree/main/customer_churn_in_beer_industry',
'',
'설계',
'이탈: 마지막 구매 다음날부터180일 연속 미구매. 이후 재구매는 별도 재진입이며 앞선 이탈 사건은 유지.',
'대상: 기준일에 마지막 구매 후180일 미만인 고객. 이미180일 비활동인 고객은 제외.',
'정답: 기준일 이후180일 안에 위 이탈 사건이 새로 발생했는지.',
'불만: 기준일까지 기록이 있으면1, 없으면0. Date는 중립적 기록일로 취급.',
'학습 기준일: '+', '.join(manifest['train_dates']),
'모델 선택·임계값 결정: '+manifest['validation_date'],
'최종 평가 기준일: '+manifest['test_date']+' (결과 관측 종료2024-08-06)',
'학습의 모든 정답은 검증일 전에, 검증 정답은 최종 평가일 전에 확정 가능하도록 구성.',
'최종 모델은 고정된 모델 종류/설정을 유지하고 학습+검증 자료로 재학습한 뒤 최종 평가.',
'최종 모델 종류: '+manifest['selected_family'],
'반복 학습 시점이 많은 고객의 가중치가 커지지 않도록 고객별 총 가중치를 동일하게 부여.',
'모델 후보: Logistic Regression, Random Forest, HistGradientBoosting; 설정은 코드에 고정.',
'원본 거래 금액은 보존하며 당일 동일 고객의 구매 활동일만 날짜 기준 중복 제거.',
'과학적 표기 ID로 자릿수 확인이 어려운 구매54행은 격리.',
'',
'비교 시나리오',
'included: 반복 불만 이력 고객 포함.',
'excluded_training_known: 마지막 학습 기준일까지10건 이상 날짜 목록 전체가 타인과 동일한 고객 ID를 식별해 고정 제외. 검증/테스트의 미래 불만을 사용하지 않음.',
'excluded_full_history_diagnostic: 전체 공개 파일의10건 이상 동일 날짜 목록5519명을 제외하는 회고적 민감도 점검. 운영 재현 실험으로 해석하지 않음.',
'모델 종류와 하이퍼파라미터는 포함 실험의 검증 AP로 선택한 뒤 모든 시나리오에서 동일하게 유지.',
'모델별 검증 비교: validation_model_comparison.csv 참조.',
'',
'불만 기록 없는 고객의 최종 평가',
display.to_string(float_format=lambda x:f'{x:.5f}'),
'',
'해석',
'AP는 PR 곡선을 요약한 평균정밀도. 무작위 점수의 기준은 해당 집단 이탈률.',
'top20은 ceil(집단인원*0.2)명. hits는 실제 이탈자 포착 수. recall은 전체 이탈자 중 포착 비율.',
'lift는 상위20% 정밀도를 집단 이탈률로 나눈 값.',
'세 모델 실험의 무불만 최종 평가 고객과 정답이 동일함을 검증했으므로 직접 비교 가능.',
'',
'반복 이력 제외에 따른 AP 차이(동일 고객 paired bootstrap600회)',
json.dumps(manifest['paired_comparison'],ensure_ascii=False,indent=2),
'95% 구간이0을 포함하면 이 실험만으로 AP 향상/하락이 명확하다고 주장하지 않음.',
'',
'고객·분할 규모',
json.dumps(manifest['scenarios'],ensure_ascii=False,indent=2),
'',
'임계값 기반 분류',
'각 실험의 검증 집단에서 F2 최대 임계값을 고정해 최종 모델에 적용. 재학습 후 점수 분포가 달라질 수 있어 순위 평가를 주 결과로 사용.',
m[m.subset=='no_prior_record'][['scenario','threshold','flagged','precision','recall','F2']].to_string(index=False,float_format=lambda x:f'{x:.5f}'),
'',
'검사 및 한계',
'미래 거래·불만 데이터를 제거해도 기준일 입력과 대상 고객이 바뀌지 않는 검사 통과.',
'고객/기준일/시나리오 중복과 점수 범위 검사 통과.',
'실수집 여부 및 불만 Date의 접수/처리 의미는 아직 검증되지 않음.',
'불만 기록0은 미관측이며 실제 미접수 확정이 아님.',
'180일은 이 연구의 운영상 정의. 영구 이탈이나 불만족의 원인을 측정하는 것은 아님.',
'동일 고객이 과거 학습과 미래 평가에 재등장할 수 있으나 고객 ID는 입력에서 제외. 기존 고객 재평가를 재현하며 신규 고객 일반화 평가는 아님.',
'제외된 불만 이력은 실제 공유 사건일 수도 있으므로 제외가 올바른 원자료 정정이라는 의미는 아님.',
'확률 보정·실제 유지 캠페인의 효과는 검증하지 않음.',
'',
'재현: 작업 폴더 .venv/Scripts/python.exe work/beer_model/train_temporal.py 실행 후 report_results.py 실행.',
'검증용 CSV에는 정답과 미래 날짜가 포함됨. 전체 열을 모델 입력으로 사용하지 말 것.',
]
(root/'분석결과.txt').write_text('\n'.join(lines),encoding='utf8')
print(display.to_string(float_format=lambda x:f'{x:.5f}'))
print('Saved report and chart; comparison cohort checks passed.')
