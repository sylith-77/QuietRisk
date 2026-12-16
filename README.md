<p align="center">
  <a href="docs/images/readme-banner.png"><img src="docs/images/readme-banner.png" width="100%" alt="QuietRisk · 불만 기록 없는 맥주 구매 고객의 구매 중단 위험과 관리 우선순위"></a>
</p>

<p align="center">맥주 구매 고객을 관리하는 담당자가 <b>이번 달에 먼저 확인할 고객</b>을 고르는 서비스입니다.<br>최근 구매일과 평소 구매 주기를 함께 살피고, 같은 인원을 관리할 때 두 선정 방식의 차이를 보여 줍니다.</p>

<p align="center">
  <a href="https://quietrisk-sylith-77.streamlit.app/"><img src="https://img.shields.io/badge/%EC%84%9C%EB%B9%84%EC%8A%A4%20%EC%97%B4%EA%B8%B0-0969DA?style=for-the-badge" height="31" alt="서비스 열기"></a>
  <a href="docs/QuietRisk_report.pdf"><img src="https://img.shields.io/badge/%EB%B3%B4%EA%B3%A0%EC%84%9C%20PDF-0A7768?style=for-the-badge" height="31" alt="보고서 PDF"></a>
  <a href="quietrisk/QuietRisk_저장결과_검토.ipynb"><img src="https://img.shields.io/badge/Notebook-475569?style=for-the-badge" height="31" alt="Notebook"></a>
  <a href="quietrisk/beer_artifacts/outer_confirmation.csv"><img src="https://img.shields.io/badge/%EC%8B%A4%ED%97%98%20%EA%B8%B0%EB%A1%9D-475569?style=for-the-badge" height="31" alt="실험 기록"></a>
</p>

<h2 align="center">핵심 성과</h2>

<p align="center">
  <a href="docs/images/readme-results.png"><img src="docs/images/readme-results.png" width="100%" alt="5개월간 1,823명씩 선정했을 때 구매 중단 고객은 최근 구매일 860명, Random Forest 901명으로 41명 순증. 방지 효과는 미측정"></a>
</p>

<details>
<summary><b>같은 예산에서 41명을 더 찾았다는 의미</b></summary>

2022년 11월부터 2023년 3월까지 월별 378·391·370·370·314명을 선정했습니다. 모델을 고정한 뒤 기존 검증 자료에서 결과를 다시 확인했습니다.

| 선정 방법 | 실제 구매 중단 고객 | 최근 구매일 대비 |
|---|---:|---:|
| 최근 구매 후 오래 지난 순서 | 860명 | 기준 |
| 로지스틱 회귀 | 870명 | +10명 |
| **Random Forest** | **901명** | **+41명** |

두 방법 모두 찾은 고객은 627명입니다. **모델만 찾은 274명에서 최근 구매일로만 찾은 233명을 뺀 순차이가 41명**입니다. 2023년 2월에는 오히려 모델이 14명 적게 찾았습니다. 여러 번 확인한 검증 구간이며, 고객이 여러 기준일에 등장하고 관찰 기간도 겹칩니다. 새 고객 집단에서 같은 차이가 날지는 확인하지 못했습니다.

[월별 결과표](quietrisk/beer_artifacts/validation_monthly_RF.csv) · [세 방법 비교](quietrisk/beer_artifacts/outer_confirmation.csv) · [모델 선택 기록](work/beer_model/final_tuning/model_decision_before_outer_validation.json)

</details>

<h2 align="center">문제 정의와 주요 기능</h2>

<p align="center">
  <a href="docs/images/readme-features.png"><img src="docs/images/readme-features.png" width="100%" alt="불만 기록이 없는 고객을 추리고, 180일 중복 선정을 제한해 위험 순위와 개인별 거래 이력을 제공"></a>
</p>

<details>
<summary><b>구매 중단을 어떻게 정의했을까요?</b></summary>

구매 기록에는 해지일이 없습니다. 구매 사이의 간격 중 **31.9%가 90일을 넘었고**, 90일 미구매에 도달한 뒤 90일 안에 다시 구매한 비율도 44.6%였습니다. 180일 기준에서는 이 비율이 34.6%로 낮아져 긴 공백을 구분하는 데 180일을 사용했습니다.

| 설계 항목 | 적용 기준 |
|---|---|
| 분석 자료 | Datakortex 맥주 구매 188,683행과 불만 301,301행. 고객 ID가 손상된 구매 54행을 분리해 19,314명의 구매 188,629행 사용 |
| 관리 후보 | 기준일에 마지막 구매로부터 90일 미만이고 그날까지 불만 기록이 없는 고객 |
| 구매 중단 정의 | 기준일 다음 날부터 180일 안에 **연속 180일 미구매**에 도달하면 양성으로 표시(D180/H180) |
| 구매 습관 | 최근 구매 경과일, 구매일 수와 금액, 구매 간격 중앙값, 평소 간격 대비 현재 공백, 최근 빈도 변화, 상품군·채널 |

같은 날 여러 번 구매해도 구매일은 하루로 세고 금액은 합산했습니다. 불만 기록이 없다는 조건은 관측 범위를 정할 뿐, 고객이 만족했다는 뜻은 아닙니다.

</details>

<h2 align="center">관리 명단에서 한 고객의 이력까지</h2>

<p align="center">
  <a href="docs/figures/service_priority.png"><img src="docs/figures/service_priority.png" width="800" alt="QuietRisk 관리 우선순위 화면에서 같은 기준일의 모델 순위와 최근 구매일 순위 비교"></a>
</p>

<table>
  <tr><th width="50%">분석 기준일과 관리 기준</th><th width="50%">고객별 위험 점수와 월별 구매 활동</th></tr>
  <tr>
    <td align="center" valign="top"><a href="docs/figures/service.png"><img src="docs/figures/service.png" width="100%" alt="분석 기준일과 관리 기준"></a></td>
    <td align="center" valign="top"><a href="docs/figures/service_customer.png"><img src="docs/figures/service_customer.png" width="100%" alt="고객별 위험 점수와 월별 구매 활동"></a></td>
  </tr>
</table>

위험 순위 1위 고객은 마지막 구매 후 **84일**이 지났습니다. 담당자는 이 고객의 월별 거래가 줄어들었는지, 최근에 이미 관리 대상으로 뽑혔는지 함께 살필 수 있습니다.

<details>
<summary><b>기준일, 관리 명단과 고객별 점수 읽기</b></summary>

1. **분석 기준일**을 고르면 그날까지 확인할 수 있는 구매·불만 기록만 표시합니다.
2. **관리 우선순위**에서 전체 순위, 모델 관리 대상, 최근 구매일 기준 대상을 바꿔 봅니다. 이미 관리한 고객은 점수가 높아도 180일 동안 다시 뽑지 않습니다.
3. **고객별 위험 분석**에서 고객을 선택하면 저장 모델이 점수를 다시 계산합니다. 화면 속 1위 고객은 마지막 구매 후 84일이 지났고 최근 90일 중 구매한 날은 하루입니다. 월별 구매금액과 거래 건수로 이전 활동을 확인할 수 있습니다.

위험 점수는 순위를 매길 때 씁니다. 83.7점이 실제 구매 중단 확률 83.7%를 뜻하지는 않습니다. 최신 기준일은 이후 정답과 관리 인원이 확정되지 않아 순위만 조회할 수 있습니다.

</details>

<h2 align="center">기술 스택과 시스템 구조</h2>

<p align="center">
  <a href="docs/images/readme-stack.png"><img src="docs/images/readme-stack.png" width="100%" alt="구매·불만 기록을 pandas로 집계하고 scikit-learn에서 시간순 검증 후 저장한 RF를 Streamlit에 연결"></a>
</p>

<details>
<summary><b>직접 구현한 범위와 저장 모델을 사용하는 방식</b></summary>

개인 프로젝트로 구매 중단 기준과 관리 정책을 설계하고, pandas로 기준일별 기록을 구성했습니다. scikit-learn의 전처리와 분류기를 학습 구간에서 적합하고, Streamlit에서 저장 모델과 관리 명단을 함께 조회하도록 구현했습니다.

관리 명단은 기준일별로 저장해 둔 결과를 읽습니다. 선택한 고객의 점수는 전처리와 모델을 함께 저장한 `model.joblib`으로 다시 계산합니다. 과거 검증 시점에는 당시 명단과 정답을 대조할 수 있지만, 최신 시점은 관찰 기간이 끝나지 않아 순위만 표시합니다.

Streamlit에는 `main` 브랜치의 `quietrisk/app.py`를 연결했습니다. 이 `portfolio` 브랜치에서는 실험 코드와 검증 결과까지 함께 읽을 수 있습니다.

</details>

<h2 align="center">실험과 기술 선택</h2>

<p align="center">
  <a href="docs/images/readme-decisions.png"><img src="docs/images/readme-decisions.png" width="100%" alt="반복 허용 시 고유 666명에서 제한 후 887명으로 증가. 두 시간 구간에서 최근 구매일보다 47명과 36명 더 찾은 RF 선택"></a>
</p>

<details>
<summary><b>반복 선정이 월별 적중 건수를 부풀린 과정</b></summary>

처음에는 매달 명단에서 구매 중단을 맞힌 건수를 합산했습니다. 동일한 고객이 여러 달 상위권에 남아 같은 관리 기회를 반복해서 쓰는 문제가 있었습니다.

[초기 정책 비교](work/beer_model/policy_replay/tables/main_four_arm_comparison.csv)에서 로지스틱 회귀 모델을 그대로 두고 선정 방식만 바꿨습니다. 반복 선정을 허용하면 1,047건을 맞혔지만 중복을 빼면 **666명**이었습니다. 한 번 선정한 고객을 180일간 제외하자 같은 예산으로 **887명**을 찾았습니다. 이후 각 방법의 선정 이력을 따로 관리하고 **서로 다른 고객을 몇 명 더 찾았는지**로 모델을 비교했습니다.

</details>

<details>
<summary><b>학습 대상과 피처 수를 바꿔 비교한 시간순 검증</b></summary>

학습 고객의 미래 180일을 모두 관찰한 뒤 검증 기간을 시작했습니다. 첫 구간(F1)은 2021년 5월부터 9월까지, 다음 구간(F2)은 2021년 10월부터 2022년 2월까지입니다. 같은 구간에서는 모든 방법이 같은 인원을 선정했습니다.

37개 피처와 중복을 줄인 30개 피처, 전체 고객 학습과 불만 무기록 고객만 학습하는 조건을 조합했습니다. 다음은 모델별로 내부 검증에서 고른 설정입니다.

| 모델과 학습 조건 | F1 순증 | F2 순증 | 최근 구매일 대비 평균 |
|---|---:|---:|---:|
| 로지스틱 회귀 · 전체 고객 · 37개 | −21명 | +63명 | +21명 |
| **Random Forest · 불만 무기록 · 37개** | **+47명** | **+36명** | **+41.5명** |

평균 순증 차이가 5명 이내면 두 구간의 안정성과 모델의 단순성을 고려하기로 했습니다. 실제 차이는 20.5명이었고 두 구간에서 모두 기준선을 넘은 Random Forest를 선택했습니다. 트리 깊이는 8, 잎당 최소 표본 수는 80으로 정했습니다.

[시간 구간과 후보 설정](work/beer_model/final_tuning/execution_settings.json) · [선정 기준 점검 기록](work/beer_model/final_tuning/selection_implementation_audit.json)

</details>

<h2 align="center">월별 구매 중단 고객 비교</h2>

<p align="center">
  <a href="docs/figures/beer_monthly.jpg"><img src="docs/figures/beer_monthly.jpg" width="800" alt="맥주 구매 중단 고객을 월별로 찾은 인원. 2023년 2월에는 최근 구매일 기준이 14명 더 많음"></a>
</p>

다섯 달 중 네 달은 Random Forest가 더 많은 고객을 찾았습니다. **2023년 2월에는 최근 구매일 기준이 14명 앞섰습니다.** 월별 차이는 +26, +13, +7, −14, +9명이었습니다.

<h2 align="center">최종 판단과 한계</h2>

두 검증 구간에서 모두 최근 구매일 기준을 앞선 **불만 기록이 없는 고객 전용 Random Forest**를 선택했습니다. 이 모델의 역할은 후속 관리 순서를 정하는 것입니다. 실제 연락이 재구매로 이어지는지는 별도 검증이 필요합니다.

<details>
<summary><b>검증 자료를 해석할 때 주의할 점</b></summary>

이전에 여러 번 확인한 기간을 사용했습니다. 고객이 여러 기준일에 등장하며 정답을 관찰하는 기간도 겹칩니다. 2024년 2월 테스트 자료도 과거 실험에서 확인한 이력이 있어 새로운 독립 평가로 해석할 수 없습니다.

</details>

<h2 align="center">자료와 실행 방법</h2>

[최종 보고서 PDF](docs/QuietRisk_report.pdf) · [실행 안내와 데이터 출처](docs/RUN_AND_DATA.md) · [기존 검증 기록](docs/VERIFICATION.md)

<details>
<summary><b>데이터 점검부터 모델 확정까지의 코드</b></summary>

| 확인할 내용 | 자료 |
|---|---|
| 데이터 검사와 피처 | [구매 ID 점검](work/beer_data_audit/preprocess_review.py) · [전처리와 탐색](work/beer_model/steps_01_07/prepare_and_eda.py) · [구매 중단 정의 비교](work/beer_model/definition_comparison/run_basic.py) |
| 정책과 학습 | [재선정 제한 실험](work/beer_model/policy_replay/evaluate.py) · [시간순 학습](work/beer_model/final_tuning/train_stage1.py) · [후보 순위](work/beer_model/final_tuning/tables/internal_candidate_ranking.csv) · [모델 확정](work/beer_model/final_tuning/finalize_model.py) |
| 서비스와 검증 | [앱](quietrisk/app.py) · [피처와 선정 정책](quietrisk/beer_pipeline.py) · [서비스 검사](quietrisk/checks_beer.py) · [저장 결과 검토 Notebook](quietrisk/QuietRisk_저장결과_검토.ipynb) |

</details>

<details>
<summary><b>Python 환경과 Streamlit 실행</b></summary>

**Python 3.12 · 저장소 루트에서 실행**합니다. 공개 앱은 휴면 상태일 수 있습니다. 로컬 앱은 포함된 데이터와 모델을 사용하므로 재학습이나 API 키가 필요 없습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run quietrisk/app.py
```

과거 실험 코드는 당시 폴더 구조와 중간 산출물을 기준으로 작성했습니다. [초기 시계열 실험](work/beer_model/train_temporal.py)과 위의 최종 모델 선정은 서로 다른 단계입니다. 앱 실행과 별도로 일부 분석에는 `matplotlib`과 `work/beer_data_audit/` 아래의 입력 파일이 필요합니다. 데이터의 실제 수집 경위와 불만 날짜가 접수일인지 처리일인지는 확인되지 않았습니다.

</details>
