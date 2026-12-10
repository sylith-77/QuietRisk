# QuietRisk

**불만 기록 없는 고객의 구매 중단 위험을 예측하고 관리 우선순위를 제공하는 머신러닝 프로젝트입니다.**

불만을 접수한 고객만 관리하면 조용히 구매를 중단하는 고객을 놓칠 수 있습니다. 같은 인원을 관리할 때 최근 구매일(Recency) 규칙보다 더 많은 고유 구매 중단 고객을 찾을 수 있는지 비교했습니다. 개인 프로젝트로 데이터 점검, 예측 대상·피처 설계, 시간순 검증과 모델 선정, 저장 모델 기반 Streamlit 서비스를 구현했습니다.

## 대표 결과

| 동일 예산의 기존 검증 재확인 | 고유 구매 중단 고객 |
|---|---:|
| 최근 구매일 규칙 | 860명 |
| 선정 Random Forest | 901명 |
| 차이 | **+41명** |

월별 378·391·370·370·314명, 총 **1,823건**을 선정하고 방법마다 별도 이력으로 **180일 재선정 제한**을 적용했습니다. **반복 사용한 기존 검증 결과이며, 실제 이탈 방지 효과나 새 독립 테스트 성능은 아닙니다.**

[저장 지표](quietrisk/beer_artifacts/metrics.json) · [기존 검증 결과표](quietrisk/beer_artifacts/outer_confirmation.csv) · [상세 보고서 PDF](docs/QuietRisk_report.pdf)

![기존 서비스 화면](docs/figures/service.png)

## 예측 대상과 처리 흐름

기준일의 최근 구매 경과일이 90일 미만이며, 그날까지 관측된 불만 기록이 없는 고객이 대상입니다. **D180/H180**은 기준일 이후 180일 안에 연속 180일 미구매 상태에 도달하는 사건입니다. 실제 해지 라벨과 다릅니다.

구매·불만 기록을 기준일까지 잘라 최근성·구매 빈도·금액·간격·활동 변화·상품군·채널 피처를 만들고 학습 구간에서 전처리를 적합했습니다. 같은 고객·예산·재선정 조건에서 모델과 Recency를 비교합니다. pandas는 기준일 데이터 구성, scikit-learn은 전처리와 LR·RF 비교, Streamlit은 고객 조회와 정책 비교에 사용했습니다.

## 실험과 모델 선정

구매 중단 정의, 37개/중복 제거 30개 피처, 전체/무불만 전용 학습 조건을 구분했습니다. 내부 시간순 검증 F1·F2의 고유 고객 순증을 우선해 **37개 피처·무불만 전용 RF**를 선정했습니다. F1 +47명, F2 +36명이었고, 모델 선택을 고정한 다음 기존 검증을 재확인했습니다.

- [시간 구간·탐색 설정](work/beer_model/final_tuning/execution_settings.json)
- [내부 후보 순위](work/beer_model/final_tuning/tables/internal_candidate_ranking.csv)
- [기존 검증 확인 전 모델 결정](work/beer_model/final_tuning/model_decision_before_outer_validation.json)
- [학습 코드](work/beer_model/final_tuning/train_stage1.py) · [모델 확정 코드](work/beer_model/final_tuning/finalize_model.py)
- [저장 결과 검토 노트북](quietrisk/QuietRisk_저장결과_검토.ipynb)

내부 검증은 두 시기뿐이며 고객 반복과 정답 관찰기간 중첩이 남습니다. 기존 검증은 여러 차례 확인했고 과거 테스트 노출 이력도 있습니다. 위험 점수는 순위 점수이며 보정된 실제 확률이 아닙니다. 최신 시점 조회에는 이후 정답과 검증된 관리 예산이 없습니다.

## 실행과 자료

Python 3.12, 저장소 루트 기준입니다. 저장 모델과 기존 실행 자료가 포함돼 있어 재학습이나 API 키가 필요하지 않습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run quietrisk/app.py
```

[실행·데이터 안내](docs/RUN_AND_DATA.md) · [이번 확인 범위](docs/VERIFICATION.md)

데이터는 [Datakortex 맥주 구매·불만 사례](https://github.com/Datakortex/Datasets/tree/main/customer_churn_in_beer_industry)입니다. 원 제공자의 권리·이용 조건을 따르며 별도 라이선스를 부여하지 않습니다. 실제 수집 경위와 불만 날짜의 접수일/처리일 의미는 미확인입니다. 불만 무기록은 실제 불만족 부재를 뜻하지 않습니다.

기존 [공개 시연 주소](https://quietrisk-sylith-77.streamlit.app/)는 2026-12-10 익명 접속에서 휴면 안내 화면을 확인했습니다. 이번 정리에서는 깨우기·재배포를 하지 않았습니다. 코드와 결과는 이 저장소에서 확인할 수 있습니다.
