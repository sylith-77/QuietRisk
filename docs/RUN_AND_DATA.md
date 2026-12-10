# QuietRisk 실행과 자료

루트 requirements.txt의 Python 3.12 전용 환경을 사용합니다. 서비스 진입점은 `quietrisk/app.py`, 전처리·선정 정책은 `quietrisk/beer_pipeline.py`입니다. 루트 README의 명령으로 시작하며 다른 프로젝트의 가상환경을 합치지 않습니다.

`quietrisk/beer_artifacts/model.joblib`은 기존 프로젝트에서 만든 전처리 포함 RF입니다. joblib은 출처를 신뢰하는 파일만 로드합니다. `metrics.json`과 `work/beer_model/final_tuning/completion_manifest.json`은 최종 결정과 모델의 관계를 기록합니다. 설치 후 앱 실행은 새 fit 없이 저장 모델을 사용합니다.

기존 공개 저장소에 있는 `quietrisk/beer_data/`의 구매·불만 CSV와 `beer_artifacts/`의 저장 스냅샷·예측을 그대로 유지했습니다. 필요한 자료를 새로 내려받거나 비공개 저장소에 연결하지 않습니다. 원자료 출처는 [Datakortex](https://github.com/Datakortex/Datasets/tree/main/customer_churn_in_beer_industry)이며 이용 조건을 임의로 변경하지 않았습니다.

학습·정의 비교 코드는 `work/beer_model/`에 있습니다. 실행 당시 소스와 집계 기록을 열람하기 위한 자료이며 학습 명령을 앱 준비 단계로 실행하지 않습니다. 기존 검증을 독립 테스트로 부르지 않습니다. 저장 결과 검토 노트북은 CSV·JSON을 읽고 집계를 대조하며 재학습하지 않습니다.

기존 main은 Streamlit 배포용으로 보존하고 portfolio는 문서·실험 근거를 포함한 공개 열람용 브랜치입니다. 신규 배포·재배포 설정 변경은 하지 않습니다.
