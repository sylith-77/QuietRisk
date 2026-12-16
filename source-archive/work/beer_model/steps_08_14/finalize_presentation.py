"""Presentation-only final polish; no model fitting or score changes."""
import pandas as pd
import run_comparison as run

root=run.ROOT
total=pd.read_csv(root/'tables/stage14_total_top20_comparison.csv')
fig,ax=run.plt.subplots(figsize=(10,5))
for i,s in enumerate(['included','excluded_training_known']):
    part=total[total.scenario.eq(s)].set_index('family').loc[['LR','HistGB','RF']]
    bars=ax.bar(run.np.arange(3)+(i-.5)*.34,part.delta_hits_vs_recency,width=.34,
                label='반복 불만 고객 포함' if i==0 else '반복 불만 고객 제외')
    ax.bar_label(bars,fmt='%+d',padding=3)
ax.set_xticks(run.np.arange(3),['LR','HistGB','RF'])
ax.axhline(0,color='#555',linewidth=.8)
ax.set(ylabel='최근 구매일 규칙 대비 추가 발견 건수',title='같은 설정의 포함·제외 비교 — 검증 상위 20%')
ax.legend()
fig.tight_layout()
fig.savefig(root/'figures/exclusion_comparison.png',dpi=150,bbox_inches='tight',pad_inches=.15)
run.plt.close(fig)
path=root/'분석결과_8-14단계.html'
doc=path.read_text(encoding='utf-8')
note='<p>고유 고객으로 중복을 제거하면 선두 모델은 1,255명, 최근 구매일 규칙은 1,241명으로 순증 14명이다. 61건을 서로 다른 고객 61명으로 해석해서는 안 된다. 원래 37개 안이 선택됐다고 해서 37개 각각의 필수성이 입증된 것은 아니다. 30개 안과의 기본 설정 차이는 HistGB 적중 3건이며, 이 정도 차이로 더 단순한 안을 배제할 강한 근거가 생겼다고 보기는 어렵다. 이번에는 사전 합의한 합계 우선 기준을 적용했고, 30개 안의 별도 튜닝은 수행하지 않았다.</p>'
anchor='<h2>공동 판단을 위한 다음 선택</h2>'
assert anchor in doc
doc=doc.replace(anchor,anchor+note,1)
path.write_text(doc,encoding='utf-8')
old=run.PREP/'분석결과_1-7단계.html'
text=old.read_text(encoding='utf-8')
nav='<p><a href="../steps_08_14/분석결과_8-14단계.html">이어서 실행한 8~14단계 모델 비교 결과 보기</a></p>'
if nav not in text:
    text=text.replace('<h1>',nav+'<h1>',1)
    old.write_text(text,encoding='utf-8')
print('Presentation finalized; model scores unchanged.')
