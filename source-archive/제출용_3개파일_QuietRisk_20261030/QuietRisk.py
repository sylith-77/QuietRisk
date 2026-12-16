"""QuietRisk 제출용 Streamlit 서비스 — 2026-10-30.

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

# === 기존 전처리·피처·선정 정책 원문 ===
"""QuietRisk beer snapshot preprocessing and fixed-budget policy, version 1.

Feature formulas reuse the approved steps_01_07/features_asof implementation.
Model inputs never include target/event/prediction date/customer identifiers.
"""
import hashlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SEED=20261029
LOG_COLUMNS=['purchase_days_30','spend_30','purchase_days_90','spend_90',
             'purchase_days_180','spend_180','purchase_days_365','spend_365',
             'purchase_days_previous90','spend_previous90','lifetime_purchase_days','lifetime_spend']


class SnapshotPreprocessor(BaseEstimator,TransformerMixin):
    def __init__(self,features,scale=False):
        self.features=features
        self.scale=scale

    def raw(self,frame):
        x=pd.DataFrame(index=frame.index)
        for name in self.features:
            if name.endswith('__missing'):
                x[name]=frame[name.removesuffix('__missing')].isna().astype(float)
            else:
                x[name]=pd.to_numeric(frame[name],errors='raise')
                if name in LOG_COLUMNS:
                    if x[name].dropna().lt(0).any():
                        raise ValueError('Negative value in log1p input: '+name)
                    x[name]=np.log1p(x[name])
        return x.astype(float)

    def fit(self,X,y=None):
        x=self.raw(X)
        self.medians_=x.median()
        if self.medians_.isna().any():
            raise ValueError('Entirely missing training feature: '+str(self.medians_[self.medians_.isna()].index.tolist()))
        filled=x.fillna(self.medians_)
        self.mean_=filled.mean()
        self.std_=filled.std(ddof=0).replace(0,1)
        self.feature_names_in_=np.array(self.features,dtype=object)
        return self

    def transform(self,X):
        x=self.raw(X).fillna(self.medians_)
        if self.scale:
            x=(x-self.mean_)/self.std_
        result=x.to_numpy(dtype=float)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite transformed input')
        return result

    def get_feature_names_out(self,input_features=None):
        return np.array(self.features,dtype=object)


def customer_weights(frame):
    w=1/frame.Customer_ID.map(frame.Customer_ID.value_counts()).to_numpy()
    return w/w.mean()


def tie_break(ids):
    return np.array([int.from_bytes(hashlib.sha256(f'{SEED}:{cid}'.encode()).digest()[:8],'big') for cid in ids],dtype=np.uint64)


def policy(rows,scores,budgets,targets=True):
    """Independent campaign, all selected customers excluded for 180 days."""
    rows=rows.reset_index(drop=True)
    scores=np.asarray(scores)
    ties=tie_break(rows.Customer_ID)
    history={}
    selections=[]
    monthly=[]
    dates=sorted(rows.prediction_date.unique())
    assert len(dates)==len(budgets) and len(rows)==len(scores)
    for date,k in zip(dates,budgets):
        ix=np.flatnonzero(rows.prediction_date.eq(date).to_numpy())
        eligible=np.array([i for i in ix if rows.Customer_ID.iat[i] not in history or
                           (date-history[rows.Customer_ID.iat[i]]).days>=180],dtype=int)
        if len(eligible)<k:
            raise ValueError(f'Budget infeasible on {date}: {len(eligible)} < {k}')
        chosen=eligible[np.lexsort((ties[eligible],-scores[eligible]))[:k]]
        part=rows.iloc[chosen].copy()
        part['score']=scores[chosen]
        selections.append(part)
        m={'prediction_date':str(pd.Timestamp(date).date()),'population':len(ix),'eligible':len(eligible),'selected':k}
        if targets:
            m['hits']=int(part.y_D180.sum())
            m['precision']=float(part.y_D180.mean())
            m['positives_in_pool']=int(rows.iloc[ix].y_D180.sum())
        monthly.append(m)
        for cid in part.Customer_ID:
            history[cid]=date
    picked=pd.concat(selections,ignore_index=True)
    assert picked.Customer_ID.nunique()==len(picked)
    return pd.DataFrame(monthly),picked


def snapshot(p,c,t):
    """Approved as-of formulas; common eligibility recency<90 applied at end."""
    t=pd.Timestamp(t)
    h=p[p.date<=t]
    days=h[['Customer_ID','date']].drop_duplicates().sort_values(['Customer_ID','date'])
    last=days.groupby('Customer_ID').date.max()
    ids=last[(t-last).dt.days<90].index.sort_values()
    x=pd.DataFrame(index=ids)
    x['recency_days']=(t-last.reindex(ids)).dt.days
    x['tenure_days']=(t-days.groupby('Customer_ID').date.min().reindex(ids)).dt.days
    x['lifetime_purchase_days']=days.groupby('Customer_ID').size().reindex(ids)
    x['lifetime_spend']=h.groupby('Customer_ID').Revenues.sum().reindex(ids)
    gaps=days.assign(gap=days.groupby('Customer_ID').date.diff().dt.days)
    for stat in ['median','mean','std']:
        x['gap_'+stat]=getattr(gaps.groupby('Customer_ID').gap,stat)().reindex(ids)
    x['gap_available']=x.gap_median.notna().astype(int)
    x['recency_to_median_gap']=x.recency_days/x.gap_median.replace(0,np.nan)
    for window in [30,90,180,365]:
        recent=h[h.date>t-pd.Timedelta(days=window)]
        dd=days[days.date>t-pd.Timedelta(days=window)]
        x[f'purchase_days_{window}']=dd.groupby('Customer_ID').size().reindex(ids,fill_value=0)
        x[f'spend_{window}']=recent.groupby('Customer_ID').Revenues.sum().reindex(ids,fill_value=0)
    lower,upper=t-pd.Timedelta(days=180),t-pd.Timedelta(days=90)
    dd=days[(days.date>lower)&(days.date<=upper)]
    prev=h[(h.date>lower)&(h.date<=upper)]
    x['purchase_days_previous90']=dd.groupby('Customer_ID').size().reindex(ids,fill_value=0)
    x['spend_previous90']=prev.groupby('Customer_ID').Revenues.sum().reindex(ids,fill_value=0)
    for prefix,now,before in [('frequency','purchase_days_90','purchase_days_previous90'),('spend','spend_90','spend_previous90')]:
        x[prefix+'_change90']=x[now]-x[before]
        x[prefix+'_ratio90']=x[now]/x[before].replace(0,np.nan)
        x[prefix+'_previous90_zero']=x[before].eq(0).astype(int)
    recent=h[h.date>lower]
    for cat in ['Beer','Snacks','Accessories']:
        amount=recent[recent.Category==cat].groupby('Customer_ID').Revenues.sum().reindex(ids,fill_value=0)
        x['category_share180_'+cat]=amount/x.spend_180.replace(0,np.nan)
    x['category_count180']=recent.groupby('Customer_ID').Category.nunique().reindex(ids,fill_value=0)
    total=recent.groupby('Customer_ID').size().reindex(ids)
    digital=recent[recent.Purchase_Channel=='Digital'].groupby('Customer_ID').size().reindex(ids,fill_value=0)
    x['digital_row_share180']=digital/total
    x['has_record_before_cutoff']=x.index.isin(set(c[(c.record_date<=t)&c.Complaints.gt(0)].Customer_ID)).astype(int)
    x.index.name='Customer_ID'
    x=x.reset_index()
    x['prediction_date']=t
    return x


import sys
from pathlib import Path
import json
import hashlib
import shutil
import urllib.request
import urllib.parse

WEBSITE_URL = "https://quietrisk-sylith-77.streamlit.app/"
REPOSITORY_URL = "https://github.com/sylith-77/QuietRisk"
SOURCE_COMMIT = 'a1c52f34b3993d17bc056406ea665dd4bb1dc807'
ASSET_SHA256 = {'.gitignore': '98df4783150b44b52c7a1b4486614102aff6c8433f862a0009e9601fec4b8274', '.streamlit/config.toml': '40e284d01c6764a83893a82bc3ef02293e824433cb25b10f99236db69f556848', 'README.md': '4670cd74beca0481ea720598edaf19605fe965ab9c8558c590d71bca5962606f', 'deployment_manifest.json': 'c930a30a7b599a45b983f0ce4a2cafa83c84bc08e7ad80c1bca320dea4e719a8', 'quietrisk/QuietRisk_저장결과_검토.ipynb': '422858970de3372efe5a2dfa9a38d5941813ce00d2b3ba2e9b5780b0f9033820', 'quietrisk/app.py': 'fcfe48cd08d89505c7580b168c75a577f2e260b1530f648b526ed61b47f7e71a', 'quietrisk/beer_artifacts/feature_importance.csv': 'fc6e1a398748e57c3d19aafd1ab9d6af05d20ed414691d02a066f1dd269b4172', 'quietrisk/beer_artifacts/fold_counts.csv': '1a5e5b525c14996245fba89a52b76b9983e6c1b10df4ea523575cab17d4de434', 'quietrisk/beer_artifacts/internal_budgets.csv': '8e0eaf44239f8f90ca49cca56ab81061a4c3cbd3bdd11e95b1fb6c1e5fd6bb82', 'quietrisk/beer_artifacts/internal_candidate_ranking.csv': 'e99220a75f4abdc42df281549dd8d9c24125578d02e2b0f43a44fe8636483988', 'quietrisk/beer_artifacts/latest_scores_no_outcomes.csv.gz': '0efebb6ee5353f39e01bfe06c4e9b6be9dd8eb3113ae0844abef2605eadf28d3', 'quietrisk/beer_artifacts/metrics.json': '006c4b8290981f0b97cf67f1b661b232257ec4d6a5f050646636073301e329ec', 'quietrisk/beer_artifacts/model.joblib': 'f4f0ecb46efa3a6a489acb010048840da4aa8ff7db321d25a964009abd373678', 'quietrisk/beer_artifacts/outer_confirmation.csv': 'ed1cecdd94f9b62b1e4e99330c25d1917ef0aa9c4c781d1a420c742f6c01dc74', 'quietrisk/beer_artifacts/service_checks.json': '2b9510449f01933ad704d95473f73af3aeb056ebe88f78814ee6c9640c5a0789', 'quietrisk/beer_artifacts/validation_monthly_LR.csv': '053c8a07fc8d477af6d481e97f9988eb64c48b7b137b968d6d908d3e02d4c5f6', 'quietrisk/beer_artifacts/validation_monthly_RF.csv': 'f51b1b0125eef2950995cc9ecb641097a19e361e1d6be35fe2d760bb3067f4fc', 'quietrisk/beer_artifacts/validation_monthly_Recency.csv': 'c0a6ffc9024f73e31972f820dcb347afe6a8bc5b53bd991e8c2b48966b78f0aa', 'quietrisk/beer_artifacts/validation_selected_LR.csv.gz': 'd6eac8104124ea333b82de204bd2939714fc030d27767a60affb5b81c59f1423', 'quietrisk/beer_artifacts/validation_selected_RF.csv.gz': '377d599e89c6365b4fff8ea422485431814c74700b730376388fd5fd1d54cf8e', 'quietrisk/beer_artifacts/validation_selected_Recency.csv.gz': '539eb8960f8e7f786d9be10fe1478cae9c747227a8a98785e5aaa3ed2ee9595c', 'quietrisk/beer_artifacts/validation_snapshots.csv.gz': '0216e28d23fa279d993804c473aedf3dd3ecefc15a6aa09d63418f4b8e24ee69', 'quietrisk/beer_data/beer_purchases.csv': 'e8928ee15fa90692ac529fa2a49d4f7f25065f93e0beb47b1bb100ef0bc5748f', 'quietrisk/beer_data/customer_complaints.csv': 'a4761e0de9d465338ba89b69535d0314da2de06c52765f5aa348de562a2f343e', 'quietrisk/beer_pipeline.py': 'c430e87f91fc5a4256267730c9f42c27a439465afa2fa1696898b8d02d5762ad', 'requirements.txt': '2a40cfce9f680da33f1fa5b9658e01c851a45059cbbe97553ea913306cd41c09', 'work/beer_data_audit/beer_purchases.csv': 'e8928ee15fa90692ac529fa2a49d4f7f25065f93e0beb47b1bb100ef0bc5748f', 'work/beer_data_audit/customer_complaints.csv': 'a4761e0de9d465338ba89b69535d0314da2de06c52765f5aa348de562a2f343e', 'work/beer_model/definition_comparison/prepared/common_snapshots_train_validation.csv.gz': '194673243ced272d17facf2c884b2821866a55e7656b125fe19cce24a3b6fef5', 'work/beer_model/final_tuning/completion_manifest.json': '815a0992f474cfcb7429b0659edf5fcc95439148065a8a054572cbc90cf37471', 'work/beer_model/final_tuning/execution_settings.json': '30a5e2bd5a0a5ca49bdf9a5336f52387e538724d03e6226b30a75410669624b1', 'work/beer_model/final_tuning/finalize_model.py': '60a89694ca9757a3490df1e9c07aea312d753d0f84adcf04c20a93ee8bb85174', 'work/beer_model/final_tuning/model_decision_before_outer_validation.json': 'fe8d1adf5609043cc7a4c18b07342070f10fd5ec64f0732326bc3ccf85526ef5', 'work/beer_model/final_tuning/stage1_manifest.json': '534e6d9c8287ae42f8e27a8184af35fe431400d465336ff3010fb821e066ab37', 'work/beer_model/final_tuning/tables/fold_counts.csv': '1a5e5b525c14996245fba89a52b76b9983e6c1b10df4ea523575cab17d4de434', 'work/beer_model/final_tuning/tables/internal_budgets.csv': '8e0eaf44239f8f90ca49cca56ab81061a4c3cbd3bdd11e95b1fb6c1e5fd6bb82', 'work/beer_model/final_tuning/tables/internal_candidate_ranking.csv': 'e99220a75f4abdc42df281549dd8d9c24125578d02e2b0f43a44fe8636483988', 'work/beer_model/final_tuning/tables/stage1_all_folds.csv': 'd93805b9a4823a387157360086da99d1a92f5a49215dfb075eda7318cf902489', 'work/beer_model/final_tuning/tables/stage1_progress.csv': 'd93805b9a4823a387157360086da99d1a92f5a49215dfb075eda7318cf902489', 'work/beer_model/final_tuning/tables/verification_checks.csv': 'e521d587f6a590611cfa81723a31698f4bf94bb6e4df0396ba45ed9105f76dcc', 'work/beer_model/final_tuning/train_stage1.py': '3ca916c62ff0d7d3e01a57ecac1d31c753a65e47c3d36c693239e59015614ea2', 'work/beer_model/steps_08_14/feature_plans.json': '9d44d59a6b31457e05a7dd36d4d2bf72a29687a29bd918905c5b71c21f4bd80c'}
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


def run_app():
    """QuietRisk beer customer service. Copied to app.py after model finalization."""
    from pathlib import Path
    import json
    import io
    import numpy as np
    import pandas as pd
    import streamlit as st
    import joblib
    from threadpoolctl import threadpool_limits

    ROOT=ensure_project_assets()/'quietrisk'
    ART=ROOT/'beer_artifacts'
    st.set_page_config(page_title='QuietRisk · 구매 중단 위험',page_icon='◉',layout='wide')
    st.markdown('''<style>
    .block-container{max-width:1400px;padding-top:2rem} h1{letter-spacing:-1.3px}
    [data-testid="stMetric"]{background:#edf5f2;border-radius:10px;padding:16px}
    [data-testid="stMetricValue"]{font-size:1.8rem}.stCaption{line-height:1.6}
    </style>''',unsafe_allow_html=True)


    @st.cache_resource
    def load_model():
        return joblib.load(ART/'model.joblib')


    @st.cache_data
    def load_data():
        report=json.loads((ART/'metrics.json').read_text(encoding='utf-8'))
        val=pd.read_csv(ART/'validation_snapshots.csv.gz',dtype={'Customer_ID':str},
                        parse_dates=['prediction_date','event_D180'])
        latest=pd.read_csv(ART/'latest_scores_no_outcomes.csv.gz',dtype={'Customer_ID':str},parse_dates=['prediction_date'])
        p=pd.read_csv(ROOT/'beer_data/beer_purchases.csv',dtype={'Customer_ID':str})
        p=p[p.Customer_ID.str.fullmatch(r'\d+')].copy()
        p['date']=pd.to_datetime(p.Date,format='%m/%d/%Y')
        c=pd.read_csv(ROOT/'beer_data/customer_complaints.csv',dtype={'Customer_ID':str})
        c['record_date']=pd.to_datetime(c.Date,format='%m/%d/%Y')
        return report,val,latest,p,c


    if not (ART/'model.joblib').exists():
        st.error('모델 준비가 완료되지 않았습니다. 배포 파일의 beer_artifacts 폴더를 확인하세요.')
        st.stop()
    bundle=load_model()
    report,val,latest,p,c=load_data()
    family=report['selected_family']
    outer=report['selected_outer']
    dates=sorted(val.prediction_date.dt.strftime('%Y-%m-%d').unique())
    date_choice=st.sidebar.selectbox('분석 기준일',dates+['최신 점수 조회 ('+report['latest_date']+')'],index=len(dates)-1)
    is_latest=date_choice.startswith('최신')
    date=pd.Timestamp(report['latest_date'] if is_latest else date_choice)
    pool=latest.copy() if is_latest else val[val.prediction_date.eq(date)].copy()
    pool['_tie']=tie_break(pool.Customer_ID)
    pool=pool.sort_values(['score','_tie'],ascending=[False,True]).reset_index(drop=True)
    pool['risk_rank']=np.arange(1,len(pool)+1)
    pool['recency_rank']=pool.recency_days.rank(method='min',ascending=False).astype(int)
    pool['risk_band']=pd.cut(pool.risk_rank/len(pool),[0,.2,.5,1],labels=['우선 검토','관찰','일반'],include_lowest=True)
    st.sidebar.title('QuietRisk')
    st.sidebar.caption('불만 기록 없는 구매 중단 위험 고객')
    st.sidebar.markdown(f'**모델** {family}\n\n**주 정의** D180/H180\n\n**모집단** 구매 경과일 90일 미만\n\n**재선정 제한** 180일')
    st.sidebar.caption('무불만은 기준일까지 관측된 불만 기록이 없다는 뜻입니다.')
    st.title('QuietRisk')
    st.write('구매 활동으로 불만 기록이 없는 고객의 구매 중단 위험을 살펴보고, 같은 관리 예산에서 Recency 규칙과 비교합니다.')
    st.caption(f'기준일 {date.date()} · 고객별 점수는 해당 날짜까지의 기록만 사용 · 위험 점수는 실제 이탈확률로 보정하지 않았습니다.')
    overview,records,ranking,customer,evaluation=st.tabs(['서비스 개요','구매·불만 기록','관리 우선순위','고객별 위험 분석','모델 검증 결과'])

    with overview:
        a,b,d,e=st.columns(4)
        a.metric('무불만 고객',f'{len(pool):,}명')
        b.metric('연속 미구매 기준','180일')
        d.metric('총 선정 예산','1,823건')
        e.metric('모델',family)
        st.subheader('어떤 고객을 찾는 서비스인가요?')
        st.write('기준일 현재 최근 90일 안에 구매했고 불만 기록이 없는 고객 중, 이후 180일 안에 연속 미구매 180일에 도달할 고객을 찾습니다. 사건 이후 재구매해도 과거 이탈 사건은 유지합니다.')
        st.info('검증에서는 선정한 고객 전원을 180일 동안 다시 선정하지 않았습니다. 규칙과 모델은 각자의 선정 이력을 관리하며 월별 같은 인원을 선정합니다.')
        st.subheader('결과를 읽는 방법')
        st.write('관리 우선순위는 점수 순위입니다. 고위험 표시는 고객이 불만족한다는 진단이 아닙니다. 검증 성능은 관측 자료의 고객 발견 결과이며 실제 접촉에 따른 이탈 방지 효과를 뜻하지 않습니다.')
        st.caption('자료: Datakortex 맥주 구매·불만 사례. 실제 수집 여부와 불만 Date의 접수일·처리일 의미는 공개 설명으로 확정되지 않았습니다.')
        st.link_button('원본 데이터 출처',report['source_urls'][0])

    with records:
        ph=p[p.date.le(date)]
        ch=c[c.record_date.le(date)]
        a,b,d=st.columns(3)
        a.metric('기준일까지 구매 기록',f'{len(ph):,}건')
        b.metric('구매 고객',f'{ph.Customer_ID.nunique():,}명')
        d.metric('불만 기록 고객',f'{ch.Customer_ID.nunique():,}명')
        st.caption('불만 기록 고객에는 구매 파일에서 연결되지 않는 고객도 포함됩니다. 손상된 고객 ID 54행은 구매 분석에서 격리했습니다.')
        left,right=st.columns(2)
        with left:
            st.subheader('월별 구매금액')
            st.line_chart(ph.set_index('date').Revenues.resample('MS').sum().rename('구매금액'))
        with right:
            st.subheader('상품군별 구매금액')
            st.bar_chart(ph.groupby('Category').Revenues.sum().rename('구매금액'))
        st.subheader('원본 기록 예시')
        st.dataframe(ph[['Customer_ID','Date','Category','Revenues','Purchase_Channel']].head(15),hide_index=True,width='stretch')
        with st.expander('불만 기록 예시와 해석'):
            st.dataframe(ch[['Customer_ID','Date','Complaints']].head(15),hide_index=True,width='stretch')
            st.write('Date는 불만 기록일이라는 중립적 의미로 사용합니다. 반복된 날짜 목록을 임의로 다른 고객의 중복으로 삭제하지 않았고, 횟수·정확한 불만 간격은 예측 입력에서 제외했습니다.')

    with ranking:
        st.subheader('불만 무기록 고객의 위험 순위')
        if is_latest:
            st.info('최신 시점은 점수 조회용입니다. 이후 180일 정답과 새로운 관리 예산은 확정되지 않아 관리 대상 선정 성과를 표시하지 않습니다.')
            display=pool.copy()
        else:
            show=st.radio('목록 범위',['전체 위험 순위','모델 관리 대상','Recency 관리 대상'],horizontal=True)
            if show=='모델 관리 대상':
                display=pool[pool.selected_model].copy()
            elif show=='Recency 관리 대상':
                display=pool[pool.selected_recency].copy()
            else:
                display=pool.copy()
            index=dates.index(date_choice)
            st.caption(f'이번 기준일 공통 예산 {report["budgets"][index]}명. 관리 대상은 앞선 선정 이력을 포함해 시간순으로 계산한 결과입니다. 높은 점수라도 180일 제한으로 이번 선정에서 제외될 수 있습니다.')
        columns=['Customer_ID','risk_rank','risk_band','score','recency_days','purchase_days_90','spend_90','frequency_ratio90','recency_rank']
        names={'Customer_ID':'고객 ID','risk_rank':'모델 순위','risk_band':'검토 구간','score':'위험 점수',
               'recency_days':'최근 구매 경과일','purchase_days_90':'90일 구매일 수','spend_90':'90일 구매금액',
               'frequency_ratio90':'직전 대비 구매 빈도 비율','recency_rank':'Recency 순위'}
        view=display[columns].rename(columns=names)
        st.dataframe(view.head(300).style.format({'위험 점수':'{:.3f}','90일 구매금액':'{:,.2f}',
                                               '직전 대비 구매 빈도 비율':'{:.2f}'},na_rep='계산 불가'),hide_index=True,width='stretch')
        st.download_button('현재 목록 전체 CSV 내려받기',view.to_csv(index=False).encode('utf-8-sig'),
                           f'quietrisk_{date.date()}.csv','text/csv')
        if not is_latest and st.checkbox('실제 결과 함께 보기 — 사후 검증'):
            st.dataframe(display[['Customer_ID','score','y_D180','event_D180','selected_model','selected_recency']].head(100),hide_index=True,width='stretch')

    with customer:
        st.subheader('고객별 위험 점수와 구매 활동')
        cid=st.selectbox('고객 선택',pool.Customer_ID.tolist(),format_func=lambda x:x)
        row=pool[pool.Customer_ID.eq(cid)].iloc[0]
        with threadpool_limits(limits=4):
            reproduced=float(bundle['pipeline'].predict_proba(pool[pool.Customer_ID.eq(cid)])[:,1][0])
        a,b,d,e=st.columns(4)
        a.metric('위험 점수',f'{reproduced*100:.1f} / 100')
        b.metric('모델 순위',f'{int(row.risk_rank):,} / {len(pool):,}')
        d.metric('최근 구매 경과일',f'{int(row.recency_days)}일')
        e.metric('최근 90일 구매일 수',int(row.purchase_days_90))
        st.caption('저장 모델로 현재 고객의 과거 피처를 다시 예측한 값입니다. 점수 자체를 실제 이탈확률로 해석하지 않습니다.')
        hist=p[p.Customer_ID.eq(cid)&p.date.le(date)].copy()
        activity=hist.set_index('date').Revenues.resample('MS').agg(['sum','count']).rename(columns={'sum':'구매금액','count':'거래 기록 수'})
        left,right=st.columns(2)
        with left:
            st.write('월별 구매금액')
            st.bar_chart(activity[['구매금액']])
        with right:
            st.write('월별 거래 기록 수')
            st.line_chart(activity[['거래 기록 수']])
        change=pd.DataFrame({'구간':['직전 90일','최근 90일'],
                             '구매일 수':[row.purchase_days_previous90,row.purchase_days_90],
                             '구매금액':[row.spend_previous90,row.spend_90]}).set_index('구간')
        st.dataframe(change.style.format({'구매일 수':'{:.0f}','구매금액':'{:,.2f}'}),width='stretch')
        st.write(f'기준일까지 관측된 불만 기록: {int(row.has_record_before_cutoff)} · 과거 구매 간격 중앙값: '+
                 (f'{row.gap_median:.1f}일' if pd.notna(row.gap_median) else '이력 부족'))
        st.dataframe(hist[['Date','Category','Revenues','Purchase_Channel']].sort_index().tail(20),hide_index=True,width='stretch')

    with evaluation:
        st.subheader('내부 시간순 검증으로 모델 선택')
        st.write(f'선정 모델: {family}, 조건 {report["selected_condition"]}. 기존 검증 구간을 열기 전에 내부 두 폴드 결과로 고정했습니다.')
        rank=pd.read_csv(ART/'internal_candidate_ranking.csv')
        st.dataframe(rank[['condition','family','feature_count','regime','params','F1_delta','F2_delta','mean_delta','worst_month']].head(12),hide_index=True,width='stretch')
        st.caption('F1·F2는 별도 캠페인입니다. 내부 표본 수가 달라 선정 예산도 폴드별로 다르지만 같은 폴드의 모든 방법은 동일합니다.')
        with st.expander('내부 폴드와 예산 상세'):
            st.dataframe(pd.read_csv(ART/'fold_counts.csv'),hide_index=True,width='stretch')
            st.dataframe(pd.read_csv(ART/'internal_budgets.csv'),hide_index=True,width='stretch')
        st.subheader('기존 검증 구간의 제한적 재확인')
        a,b,d,e=st.columns(4)
        a.metric('Recency 고유 적중',f'{report["recency_outer_hits"]}명')
        b.metric('선정 모델 고유 적중',f'{outer["hits"]}명',f'{outer["delta_unique"]:+d}명')
        d.metric('모델만 발견',f'{outer["model_only"]}명')
        e.metric('규칙만 발견',f'{outer["rule_only"]}명')
        cm=pd.read_csv(ART/f'validation_monthly_{family}.csv')
        st.dataframe(cm,hide_index=True,width='stretch')
        st.bar_chart(cm.set_index('prediction_date')[['hits','recency_hits']].rename(columns={'hits':'선정 모델','recency_hits':'Recency'}),stack=False)
        st.warning('이 검증 구간은 여러 실험에서 이미 사용했습니다. 독립적인 테스트 성능이 아니며, 이번에 최종 테스트를 추가 평가하지 않았습니다.')
        st.write(f'같은 사건을 양쪽이 찾은 {outer["matched_events"]}건의 선정 시점 차이 중앙값: {outer["paired_advance_median"]}일. 양수면 모델이 더 일찍 선정했습니다.')
        st.subheader('범위와 한계')
        st.write('실수집 여부·불만 기록일 의미는 미확인입니다. 이탈은 180일 연속 미구매 사건이며 실제 해지 상태가 아닙니다. 과거 2024-02-08 테스트를 본 이력이 있어 해당 구간을 완전히 새로운 독립 테스트라고 부르지 않습니다.')
        st.caption('보조 D90/H180 및 이전 기본 모델의 정책 비교는 제출 보고서에 보존했습니다. 이번 본 튜닝은 D180/H180만 사용했습니다.')
        report_path=ROOT/'outputs/QuietRisk_과제보고서.html'
        if report_path.exists():
            st.download_button('과제 보고서 HTML 내려받기',report_path.read_bytes(),'QuietRisk_과제보고서.html','text/html')


if __name__ == "__main__":
    run_app()
