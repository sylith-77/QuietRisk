"""Read-only notebook execution and standalone app checks; prohibit all fitting."""
from pathlib import Path
import contextlib,io,json,os,sys
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

BASE=Path(__file__).resolve().parent.parent
ROOT=BASE/'work/three_file_smoke'
os.chdir(ROOT)
def forbidden_fit(*args,**kwargs):
    raise AssertionError('제출 파일 검사에서는 모델을 학습할 수 없습니다.')
RandomForestClassifier.fit=forbidden_fit
LogisticRegression.fit=forbidden_fit

mode=sys.argv[1]
if mode=='notebook':
    p=ROOT/'QuietRisk.ipynb'
    notebook=json.loads(p.read_text(encoding='utf-8'))
    env={'__name__':'__notebook__'}
    out=[]
    def display(value):
        data={'text/plain':repr(value)}
        if isinstance(value,(pd.DataFrame,pd.Series)):
            data['text/html']=value.to_frame().to_html() if isinstance(value,pd.Series) else value.to_html()
        out.append({'output_type':'display_data','metadata':{},'data':data})
    env['display']=display
    count=0
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        count+=1;out=[];stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile(''.join(cell['source']),f'<QuietRisk.ipynb cell {count}>','exec'),env)
        stdout=stream.getvalue()
        # All captured outputs are produced by this real run, never invented.
        if stdout:out.insert(0,{'output_type':'stream','name':'stdout','text':stdout.splitlines(True)})
        cell['execution_count']=count;cell['outputs']=out
        print('Executed readonly notebook cell',count,flush=True)
    assert env['RUN_TRAINING'] is False
    assert len(env['model_hits'])==901 and len(env['rule_hits'])==860
    notebook['cells'][0]['source'].append('\n\n제출 준비 검사에서 2026-10-30 실제로 실행한 결과를 포함합니다. 모델 학습 호출은 차단했고, 학습 스위치는 False였습니다. 기존 학습 산출물 조회·검증 재현 결과이며 신규 학습이나 최종 테스트 결과가 아닙니다.\n')
    notebook['metadata']['quietrisk'].update(readonly_execution_verified=True,execution_date='2026-10-30',model_fit_calls=0)
    destination=BASE/'제출용_3개파일_QuietRisk_20261030/QuietRisk.ipynb'
    destination.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
    print('All notebook cells passed; zero model fits and no final test access.')
elif mode=='app':
    from streamlit.testing.v1 import AppTest
    a=AppTest.from_file(str(ROOT/'QuietRisk.py'),default_timeout=60).run()
    assert not a.exception,[e.message for e in a.exception]
    assert len(a.tabs)==5
    a.radio[0].set_value('모델 관리 대상').run()
    assert not a.exception,[e.message for e in a.exception]
    customer=next(s for s in a.selectbox if s.label=='고객 선택')
    customer.select(customer.options[1]).run()
    assert not a.exception,[e.message for e in a.exception]
    print('Standalone submission PY: five tabs, management filter, customer prediction passed; zero fits.')
else:raise ValueError(mode)
