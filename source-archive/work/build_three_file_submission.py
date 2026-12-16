"""Exactly one HWP, one analysis notebook, one executable Streamlit PY."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess,textwrap,zipfile

BASE=Path(__file__).resolve().parent.parent
REPO=BASE/'work/quietrisk_cloud'
OUT=BASE/'제출용_3개파일_QuietRisk_20261030'
OUT.mkdir(exist_ok=True)
GIT=['git','-c','safe.directory='+REPO.as_posix(),'-C',str(REPO)]
COMMIT=subprocess.check_output(GIT+['rev-parse','HEAD'],text=True).strip()
paths=[p for p in subprocess.check_output(GIT+['ls-files','-z']).decode().split('\0') if p]
blobs={p:subprocess.check_output(GIT+['show',COMMIT+':'+p]) for p in paths}
assets={p:hashlib.sha256(b).hexdigest() for p,b in blobs.items()}
pipeline=blobs['quietrisk/beer_pipeline.py'].decode('utf-8')
service=blobs['quietrisk/app.py'].decode('utf-8')
training=blobs['work/beer_model/final_tuning/train_stage1.py'].decode('utf-8')

bootstrap='''
import sys
from pathlib import Path
import json
import hashlib
import shutil
import urllib.request
import urllib.parse

WEBSITE_URL = "https://quietrisk-sylith-77.streamlit.app/"
REPOSITORY_URL = "https://github.com/sylith-77/QuietRisk"
SOURCE_COMMIT = __COMMIT__
ASSET_SHA256 = __ASSETS__
RUNTIME_PROJECT = Path(__file__).resolve().parent / "_quietrisk_runtime" / "project"

def ensure_project_assets(include_research=False):
    """Fetch the original frozen project assets, verify SHA-256, then cache locally.

    Network access is needed on first use. Cached valid assets are used offline.
    No fitting, tuning, or final-test evaluation occurs here.
    """
    required = [p for p in ASSET_SHA256 if p.startswith("quietrisk/beer_artifacts/")
                or p.startswith("quietrisk/beer_data/")]
    if include_research:
        required = list(ASSET_SHA256)
    RUNTIME_PROJECT.mkdir(parents=True, exist_ok=True)
    valid_by_hash = {}
    for relative in required:
        target = RUNTIME_PROJECT / relative
        expected = ASSET_SHA256[relative]
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            valid_by_hash[expected] = target
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if expected in valid_by_hash:
            shutil.copyfile(valid_by_hash[expected], target)
            continue
        url = ("https://raw.githubusercontent.com/sylith-77/QuietRisk/"
               + SOURCE_COMMIT + "/" + urllib.parse.quote(relative, safe="/"))
        request = urllib.request.Request(url, headers={"User-Agent": "QuietRisk-submission/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
        except Exception as exc:
            raise RuntimeError("처음 실행할 때 GitHub의 모델·데이터 다운로드가 필요합니다. "
                               "인터넷 연결을 확인해 주세요: " + relative) from exc
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("저장 모델/데이터 무결성 검사 실패: " + relative)
        temporary = target.with_name(target.name + ".download")
        temporary.write_bytes(payload)
        temporary.replace(target)
        valid_by_hash[expected] = target
    return RUNTIME_PROJECT

# Original saved model refers to beer_pipeline.SnapshotPreprocessor.
# Register these unchanged inline definitions under that original module name.
sys.modules.setdefault("beer_pipeline", sys.modules[__name__])
'''.replace('__COMMIT__',repr(COMMIT)).replace('__ASSETS__',repr(assets))

service=service.replace('from beer_pipeline import SEED,tie_break\n','')
service=service.replace('ROOT=Path(__file__).resolve().parent',
                        "ROOT=ensure_project_assets()/'quietrisk'",1)
doc='''"""QuietRisk 제출용 Streamlit 서비스 — 2026-10-30.

정확히 3개 제출 파일 중 PY 소스입니다.
전처리·피처 생성·정책 구현과 실제 Streamlit 서비스를 이 파일 하나로 구성했습니다.
기존 GitHub 소스의 모델/분석 조건은 바꾸지 않았습니다.

환경 설치 (Python 3.12):
python -m pip install streamlit==1.66.1 scikit-learn==1.9.1 pandas==3.1.0 numpy==2.5.4 joblib==1.6.0 threadpoolctl==3.7.0

실행:
python -m streamlit run QuietRisk.py

첫 실행은 기존 공개 GitHub에서 고정 커밋의 모델·데이터를 내려받습니다.
SHA-256을 확인하고 _quietrisk_runtime 폴더에 캐시합니다.
유효한 캐시가 있으면 다시 내려받지 않습니다. 일반 실행에 재학습은 없습니다.
데이터·모델은 ZIP의 추가 파일이 아니라 실행 시 확보하는 외부 자원입니다.
웹 서비스: https://quietrisk-sylith-77.streamlit.app/
"""
'''
py=doc+'\n# === 기존 전처리·피처·선정 정책 원문 ===\n'+pipeline+'\n'+bootstrap
py+='\n\ndef run_app():\n'+textwrap.indent(service,'    ')
py+='\n\nif __name__ == "__main__":\n    run_app()\n'
ast.parse(py)
(OUT/'QuietRisk.py').write_text(py,encoding='utf-8')

cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s):
    ast.parse(s)
    cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[], 'source':s.splitlines(True)})

md('''# QuietRisk 머신러닝 프로젝트

**제출 파일:** 한글 보고서 1개 + 이 노트북 1개 + `QuietRisk.py` 1개.

- Website / 배포 URL: https://quietrisk-sylith-77.streamlit.app/
- GitHub: https://github.com/sylith-77/QuietRisk
- README: https://github.com/sylith-77/QuietRisk/blob/main/README.md

이 노트북은 기존 구현과 저장 산출물을 제출 형식에 맞게 정리한 버전입니다.
과거 노트북 실행 이력인 것처럼 출력이나 실행 번호를 꾸미지 않았습니다.
기본 실행은 자료 확인·기존 검증 재현만 수행합니다. **추가 학습은 기본 비활성화**이며 최종 테스트를 읽지 않습니다.

## 1. 검증하려는 문제와 고정 조건

불만 기록 없는 고객을 동일한 관리 예산으로 관리할 때, 최근 구매일 규칙보다 더 많은 고유 구매 중단 위험 고객을 찾을 수 있는지 검증합니다.

- 주 정의: D180/H180. 이후 180일 안에 연속 180일 미구매 사건에 도달하면 양성입니다. 이후 재구매해도 과거 사건은 유지합니다.
- 보조 정의: D90/H180 기존 비교를 보존합니다.
- 평가 대상: 기준일 구매 경과일 90일 미만, 기준일까지 불만 기록 없음인 공통 고객.
- 모든 선정 고객에게 180일 재선정 제한을 적용하고 방법별로 선정 이력을 관리합니다.
- 기존 검증 월별 예산: 378·391·370·370·314명, 총 1,823건.
- 우선 지표: 동일 정책 Recency 대비 고유 이탈 고객 순증.

## 2. 환경과 자료 준비

Python 3.12에서 다음 패키지를 설치한 뒤 셀을 위에서부터 실행합니다.

```text
streamlit==1.66.1 scikit-learn==1.9.1 pandas==3.1.0 numpy==2.5.4 joblib==1.6.0 threadpoolctl==3.7.0
```

첫 실행은 인터넷이 필요합니다. 함께 제출한 PY가 기존 고정 GitHub 커밋의 파일을 검증해 캐시합니다.
다음 셀은 PY를 **모듈로 읽기만** 하므로 Streamlit 서비스나 학습을 시작하지 않습니다.
''')
code('''from pathlib import Path
import importlib.util
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

PY_FILE = Path.cwd() / "QuietRisk.py"
assert PY_FILE.is_file(), "노트북과 QuietRisk.py를 같은 폴더에 두세요."
spec = importlib.util.spec_from_file_location("quietrisk_submission", PY_FILE)
submission = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = submission
spec.loader.exec_module(submission)
PROJECT = submission.ensure_project_assets(include_research=True)
ARTIFACTS = PROJECT / "quietrisk/beer_artifacts"
EXPERIMENT = PROJECT / "work/beer_model/final_tuning"
REPORT = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
print("고정 원본 커밋:", submission.SOURCE_COMMIT)
print("선정 모델:", REPORT["selected_family"], REPORT["selected_condition"])
''')
md('''## 3. 전체 데이터·변수 확인 및 기존 정제 재사용

비정상 구매 ID 54행을 격리하고 날짜는 원본 형식으로 변환합니다.
완전 중복 구매는 별도 거래일 가능성을 배제할 수 없어 유지하며, 빈도는 서로 다른 구매일 수로 계산합니다.
불만 날짜 반복 현상 때문에 정교한 불만 강도 대신 기준일까지 관측된 기록 존재 여부만 사용합니다.
''')
code('''purchases = pd.read_csv(PROJECT / "quietrisk/beer_data/beer_purchases.csv", dtype={"Customer_ID": str})
complaints = pd.read_csv(PROJECT / "quietrisk/beer_data/customer_complaints.csv", dtype={"Customer_ID": str})
bad_id = ~purchases.Customer_ID.str.fullmatch(r"\\d+")
print("원본 구매 / 불만 행:", len(purchases), len(complaints))
print("비정상 구매 ID 격리:", int(bad_id.sum()))
assert int(bad_id.sum()) == 54
valid_purchases = purchases.loc[~bad_id].copy()
valid_purchases["date"] = pd.to_datetime(valid_purchases.Date, format="%m/%d/%Y")
complaints["record_date"] = pd.to_datetime(complaints.Date, format="%m/%d/%Y")
display(valid_purchases.head())
display(complaints.head())
display(valid_purchases.isna().sum().to_frame("결측 행"))
''')
md('''## 4. 학습 구간 EDA·타겟 관계·중복 피처 검토

기존 준비 스냅숏을 사용하며 기존 검증·최종 테스트를 EDA 및 내부 선택에 섞지 않습니다.
상관관계는 인과관계가 아니며, 반복 고객 시점을 독립 고객으로 해석하지 않습니다.
37개와 30개 피처 정의는 원본 JSON을 그대로 사용합니다. 높은 상관만으로 자동 제거하지 않습니다.
''')
code('''common_frame = pd.read_csv(
    PROJECT / "work/beer_model/definition_comparison/prepared/common_snapshots_train_validation.csv.gz",
    dtype={"Customer_ID": str}, parse_dates=["prediction_date", "outcome_end", "event_D180"])
train_frame = common_frame.loc[common_frame.split.eq("train")].copy()
quiet_train = train_frame.loc[train_frame.has_record_before_cutoff.eq(0)].copy()
assert len(train_frame) == 116594
assert train_frame.recency_days.lt(90).all()
print("전체 학습 / 무불만 학습 고객 시점:", len(train_frame), len(quiet_train))
print("무불만 학습 고유 고객:", quiet_train.Customer_ID.nunique())
display(quiet_train.select_dtypes(include="number").describe().T)
eda_columns = ["recency_days", "purchase_days_90", "spend_90", "purchase_days_180",
               "spend_180", "gap_median", "gap_std", "frequency_ratio90", "y_D180"]
display(quiet_train[eda_columns].corr(method="spearman").round(3))
feature_sets = json.loads((PROJECT / "work/beer_model/steps_08_14/feature_plans.json").read_text(encoding="utf-8"))
original37 = feature_sets["original37"]
deduplicated30 = feature_sets["deduplicated30"]
assert len(original37) == 37 and len(deduplicated30) == 30
display(pd.DataFrame({"30개에서 제외한 피처": [f for f in original37 if f not in deduplicated30]}))
''')
md('''## 5. 기준일 피처 생성·결측 대체·변환·스케일링·고객 가중치·선정 정책

아래 코드는 기존 `beer_pipeline.py` 구현 원문입니다. 클래스의 `fit`을 정의하지만 이 셀에서 학습하지는 않습니다.
통계는 학습 구간에서만 계산합니다. LR에는 스케일링을 적용하고 RF는 같은 결측·로그 변환 구조를 사용합니다.
고객 ID·예측 날짜·사건일·정답 라벨은 피처에 포함하지 않습니다.
''')
code(pipeline)
code('''for cutoff in ["2020-11-08", "2021-04-08"]:
    cutoff = pd.Timestamp(cutoff)
    full_history = snapshot(valid_purchases, complaints, cutoff)
    truncated_history = snapshot(
        valid_purchases.loc[valid_purchases.date.le(cutoff)],
        complaints.loc[complaints.record_date.le(cutoff)], cutoff)
    pd.testing.assert_frame_equal(full_history, truncated_history)
print("예측 시점 이후 구매·불만 기록을 제거해도 동일한 피처입니다.")
''')
md('''## 6. 학습·검증 분리 및 내부 시간순 튜닝 구현

네 조건 A=37개/전체, B=30개/전체, C=37개/무불만, D=30개/무불만을 비교했습니다.
내부 F1·F2는 별도 캠페인이고, 같은 폴드의 모든 방법에 같은 예산·180일 제한을 적용합니다.
라벨 관측 종료일이 각 검증 시작일보다 앞섭니다. 기존 외부 검증은 내부 선택에 사용하지 않습니다.
''')
code('''display(pd.read_csv(ARTIFACTS / "fold_counts.csv"))
display(pd.read_csv(ARTIFACTS / "internal_budgets.csv"))
settings = json.loads((EXPERIMENT / "execution_settings.json").read_text(encoding="utf-8"))
print(json.dumps(settings["folds"], ensure_ascii=False, indent=2))
print(json.dumps(settings["grid"], ensure_ascii=False, indent=2))
''')
md('''### 기존 LR/RF 학습·평가·선정 코드 전체

아래는 GitHub 고정 커밋의 `train_stage1.py` 전체 구현입니다.
노트북에서 실행 가능하도록 `ROOT`만 내려받은 프로젝트 위치로 바꾸고, 파일의 `__main__` 자동 실행부는 제거했습니다.
이 셀은 함수 정의만 수행합니다. 실제 학습은 다음의 별도 명시적 스위치로만 실행할 수 있습니다.
''')
adapted=training.replace('ROOT=Path(__file__).resolve().parent',"ROOT=PROJECT/'work/beer_model/final_tuning'",1)
adapted=adapted.replace("if __name__=='__main__':\n    main()",'# 노트북에서는 main()을 자동 호출하지 않습니다.')
assert "if __name__=='__main__':" not in adapted
code(adapted)
md('''### 선택적 재학습 — 기본 실행하지 않음

기존 결과 확인에는 아래 스위치를 바꿀 필요가 없습니다.
True로 바꾸면 내부 48회 탐색을 다시 수행할 수 있으므로 별도 실험으로 관리해야 합니다.
현재 제출본을 만드는 과정에서는 재학습·하이퍼파라미터 탐색·최종 테스트를 실행하지 않았습니다.
''')
code('''RUN_TRAINING = False
if RUN_TRAINING:
    main()
else:
    print("추가 학습을 실행하지 않습니다. 다음 셀에서 기존 저장 결과를 확인합니다.")
''')
md('''## 7. 내부 검증 결과·피처 유지/제거 판단·최종 후보

Recency 대비 폴드별 고유 고객 순증을 우선합니다. 작은 차이면 단순한 LR을 우선하되 안정성도 고려합니다.
최종 RF C의 내부 순증은 +47명·+36명, 평균 +41.5명입니다. 평균은 별도 두 기간의 지표 평균입니다.
30개 피처 대비 작은 평균 차이만으로 모든 37개 피처가 필수라고 결론 내리지 않습니다.
''')
code('''ranking = pd.read_csv(ARTIFACTS / "internal_candidate_ranking.csv")
display(ranking)
decision = json.loads((EXPERIMENT / "model_decision_before_outer_validation.json").read_text(encoding="utf-8"))
print(json.dumps(decision, ensure_ascii=False, indent=2))
''')
md('''## 8. 저장 모델을 통한 기존 검증 재현 — 추가 학습 없음

이 구간은 이미 반복 사용된 기존 검증의 재확인이며 독립적인 최종 테스트가 아닙니다.
아래는 저장 모델을 불러와 기존 검증 점수를 재현합니다. 새 모델을 학습하지 않습니다.
고유 고객 순증 = 모델 고유 적중 - 규칙 고유 적중 = 모델만 발견 - 규칙만 발견입니다.
''')
code('''validation = pd.read_csv(ARTIFACTS / "validation_snapshots.csv.gz", dtype={"Customer_ID": str},
                         parse_dates=["prediction_date", "event_D180"])
bundle = joblib.load(ARTIFACTS / "model.joblib")
with threadpool_limits(limits=4):
    scores = bundle["pipeline"].predict_proba(validation)[:, 1]
assert np.allclose(scores, validation.score, atol=1e-12)
budgets = [378, 391, 370, 370, 314]
model_months, model_selected = policy(validation, scores, budgets)
rule_months, rule_selected = policy(validation, validation.recency_days.to_numpy(), budgets)
model_hits = set(model_selected.loc[model_selected.y_D180.eq(1), "Customer_ID"])
rule_hits = set(rule_selected.loc[rule_selected.y_D180.eq(1), "Customer_ID"])
assert len(model_selected) == model_selected.Customer_ID.nunique() == 1823
assert len(rule_selected) == rule_selected.Customer_ID.nunique() == 1823
assert (len(model_hits), len(rule_hits)) == (901, 860)
print("モデル / Recency / 고유 순증:", len(model_hits), len(rule_hits), len(model_hits)-len(rule_hits))
print("모델만 / 규칙만 / 양쪽 발견:", len(model_hits-rule_hits), len(rule_hits-model_hits), len(model_hits&rule_hits))
monthly = model_months[["prediction_date", "selected", "hits"]].copy()
monthly["recency_hits"] = rule_months.hits.to_numpy()
monthly["delta"] = monthly.hits - monthly.recency_hits
display(monthly)
print("시점 단위 Recall 분모(중복 고객 포함):", int(validation.y_D180.sum()))
print("RF 시점 단위 Recall:", len(model_hits)/validation.y_D180.sum())
print("평가 대상 고유 고객:", validation.Customer_ID.nunique())
'''.replace('モデル','모델'))
md('''## 9. 피처 중요도·종합 판단·한계

불순도 중요도는 인과적 기여도가 아닙니다. 중복·상관 피처 사이에 중요도가 나뉠 수 있습니다.
실수집 여부와 불만 날짜 의미는 미확인이고, 무불만은 관측 기록 없음만 뜻합니다.
두 내부 기간 및 반복 사용된 기존 검증만으로 시기에 무관한 개선을 확정하지 않습니다.
위험 점수는 보정된 실제 확률이 아니며, 실제 접촉의 매출·이탈 방지 효과를 입증하지 않았습니다.
''')
code('''display(pd.read_csv(ARTIFACTS / "feature_importance.csv"))
print(json.dumps(REPORT["limitations"], ensure_ascii=False, indent=2))
assert REPORT["test_evaluated"] is False
print("이번 최종 테스트 추가 평가: 없음")
''')
md('''## 10. 실제 서비스 실행

함께 제출한 `QuietRisk.py`에 서비스·전처리 구현이 모두 들어 있습니다.
터미널에서 `python -m streamlit run QuietRisk.py`를 실행합니다.
노트북을 읽거나 저장 결과를 확인하는 동안 서비스 실행 프로세스를 자동 시작하지 않습니다.

배포 주소: https://quietrisk-sylith-77.streamlit.app/

서비스는 개요, 구매·불만 기록, 관리 우선순위, 고객별 위험 분석, 모델 검증 결과를 제공합니다.
파일 3개라는 제출 규격을 맞추기 위해 데이터·모델은 소스에서 기존 고정 GitHub 커밋으로 연결했습니다.
''')
for i,c in enumerate(cells):c['id']=f'quietrisk-{i:02d}'
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
 'language_info':{'name':'python','version':'3.12'},'quietrisk':{'source_commit':COMMIT,'training_by_default':False,
 'notebook_assembled_from_existing_sources':True,'historical_execution_outputs_fabricated':False}},
 'nbformat':4,'nbformat_minor':5}
(OUT/'QuietRisk.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
source_hwp=BASE/'제출용_QuietRisk_20261030/머신러닝 산출물_20261030(v1.6)_QuietRisk_제출본.hwp'
shutil.copy2(source_hwp,OUT/'QuietRisk_보고서.hwp')
archive=BASE/'QuietRisk_머신러닝프로젝트.zip'
names=['QuietRisk_보고서.hwp','QuietRisk.ipynb','QuietRisk.py']
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for name in names:z.write(OUT/name,name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==3 and set(Path(n).suffix for n in z.namelist())=={'.hwp','.ipynb','.py'}
audit={'archive':str(archive),'files':names,'source_commit':COMMIT,'notebook_code_cells':sum(c['cell_type']=='code' for c in cells),
 'notebook_training_default':False,'new_model_fits':0,'new_test_evaluations':0,
 'report_unchanged':hashlib.sha256(source_hwp.read_bytes()).hexdigest()==hashlib.sha256((OUT/names[0]).read_bytes()).hexdigest(),
 'sha256':{name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in names},
 'first_run_requires_internet':True,'app_smoke_test':'pending'}
(BASE/'work/cloud_deployment_evidence/three_file_submission.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'zip':str(archive),'files':names,'bytes':archive.stat().st_size},ensure_ascii=True))
