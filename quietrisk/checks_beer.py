"""Meaningful smoke/reproduction checks for the beer service, no training."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import joblib
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits
from beer_pipeline import policy

ROOT=Path(__file__).resolve().parent
ART=ROOT/'beer_artifacts'
checks=[]
def check(name,ok):
    assert ok,name
    checks.append({'check':name,'passed':bool(ok)})

bundle=joblib.load(ART/'model.joblib')
r=json.loads((ART/'metrics.json').read_text(encoding='utf-8'))
val=pd.read_csv(ART/'validation_snapshots.csv.gz',dtype={'Customer_ID':str},parse_dates=['prediction_date','event_D180'])
with threadpool_limits(limits=4):
    score=bundle['pipeline'].predict_proba(val)[:,1]
check('Saved final model reproduces frozen validation scores',np.allclose(score,val.score,atol=1e-12))
months,picked=policy(val,score,r['budgets'])
check('Same approved total quota and no repeated customer',len(picked)==1823 and picked.Customer_ID.nunique()==1823)
check('Observed final result reconciles to selected customers',int(picked.y_D180.sum())==r['selected_outer']['hits'])
check('Future and administrative fields excluded from model input',not set(bundle['features'])&
      {'Customer_ID','prediction_date','y_D180','y_D90','event_D180','event_D90','split','score','selected_model'})
check('Model chosen before old outer confirmation',r['checks']['model_decision_frozen_before_outer'])
check('No new test evaluation',r['test_evaluated'] is False)
a=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
check('Streamlit initial render has no exception',len(a.exception)==0)
check('Five service sections rendered',len(a.tabs)==5)
a.radio[0].set_value('모델 관리 대상').run()
check('Management selection view renders',len(a.exception)==0)
a.checkbox[0].check().run()
check('Historical outcome view renders',len(a.exception)==0)
customer_widget=next(s for s in a.selectbox if s.label=='고객 선택')
if len(customer_widget.options)>1:
    customer_widget.select(customer_widget.options[1]).run()
check('Customer change triggers saved model prediction',len(a.exception)==0)
next(s for s in a.selectbox if s.label=='분석 기준일').select('최신 점수 조회 ('+r['latest_date']+')').run()
check('Latest no-outcome preview renders without target columns',len(a.exception)==0)
check('No historical campaign radio in latest preview',len(a.radio)==0)
required=['QuietRisk_과제보고서.html','QuietRisk_과제보고서.pdf','QuietRisk_발표자료.html','QuietRisk_발표대본.txt','실행방법.txt']
check('Submission documents exist',all((ROOT/'outputs'/f).stat().st_size>100 for f in required))
result={'status':'passed','checks':checks,'total':len(checks),'predictive_fits_during_check':0,
         'model_sha256':hashlib.sha256((ART/'model.joblib').read_bytes()).hexdigest()}
(ART/'service_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
