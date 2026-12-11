import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from src.train_revised import load, Clean
from src.final_checks import predict_batch
import joblib, __main__
ROOT=Path(__file__).resolve().parent
R=ROOT/'reports_revised'
st.set_page_config(page_title='TRUST ISSUES | Credit Risk Analytics',page_icon='📊',layout='wide')
@st.cache_data
def dataset(): return load()
@st.cache_data
def read(name): return pd.read_csv(R/name)
@st.cache_resource
def model():
    __main__.Clean=Clean
    return joblib.load(R/'best.joblib')
def chart(fig):
    fig.update_layout(template='plotly_white' if light else 'plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',colorway=['#395d9d','#8270d5','#169b9b','#d29a52'],margin=dict(l=15,r=15,t=45,b=15))
    fig.update_layout(font=dict(color=fg),title_font=dict(color=fg),legend=dict(font=dict(color=fg),title_font=dict(color=fg)))
    fig.update_xaxes(tickfont=dict(color=fg),title_font=dict(color=fg),gridcolor=edge)
    fig.update_yaxes(tickfont=dict(color=fg),title_font=dict(color=fg),gridcolor=edge)
    fig.update_coloraxes(colorbar=dict(tickfont=dict(color=fg),title=dict(font=dict(color=fg))))
    st.plotly_chart(fig,use_container_width=True,theme=None)
def download(df,name):
    st.download_button('↓ Download CSV',df.to_csv(index=False),name,mime='text/csv',key='download_'+name)
d=dataset(); nums=[c for c in d.select_dtypes('number') if c not in ['TARGET','SK_ID_CURR']]; cats=list(d.select_dtypes('object').columns)
sections={"Overview":["Project overview","Dataset summary"],"Data Analysis":["Exploratory analysis","Data quality","Statistical analysis"],"Methodology":["Feature engineering"],"Model Performance":["Model comparison","Evaluation and OLS"],"Risk Prediction":["Applicant prediction"],"Reports":["Model interpretation","Download results"]}
brand,nav,sub,theme=st.columns([2.1,1.5,1.7,.8])
brand.markdown('<div class="brand">TRUST ISSUES<span>.</span></div><div class="micro">CREDIT RISK ANALYTICS</div>',unsafe_allow_html=True)
section=nav.selectbox('Section',list(sections))
page=sub.selectbox('Page',sections[section],key='page_'+section)
light=not theme.toggle('Dark mode',value=False)
bg,fg,panel,edge,muted=('#f4f6fa','#17253d','#ffffff','#dce3ee','#52647c') if light else ('#101827','#eaf0fa','#1b2638','#35445b','#a9b8cf')
st.markdown(f"""<style>
.stApp{{background:{bg};color:{fg}}} [data-testid=stHeader]{{background:transparent}} .block-container{{max-width:1320px;padding-top:3rem}} .stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,[data-testid=stMetricValue]{{color:{fg}}} .brand{{font-size:26px;font-weight:850;letter-spacing:-1px;color:{fg};margin-top:12px}} .brand span{{color:#7664db}} .micro{{font-size:11px;letter-spacing:1.6px;color:{muted}}} [data-baseweb=select]>div,[data-baseweb=input]>div{{background:{panel};border-color:{edge};color:{fg}}} [data-testid=stMetric]{{background:{panel};border:1px solid {edge};border-radius:12px;padding:20px}} [data-testid=stPlotlyChart]{{background:{panel};border:1px solid {edge};border-radius:12px;padding:12px;animation:appear .35s ease-out}} @keyframes appear{{from{{opacity:.3;transform:translateY(5px)}}to{{opacity:1;transform:translateY(0)}}}} .hero{{background:linear-gradient(115deg,#142641,#34476e);padding:38px;border-radius:16px;margin:24px 0;color:white}} .hero h1{{color:white!important;font-size:42px;letter-spacing:-1.5px;margin:10px 0}} .hero p{{color:#dbe6fa!important;max-width:720px}} .eyebrow{{font-size:12px;letter-spacing:2px;color:#c5baff}} .stButton button,.stDownloadButton button{{border-radius:8px}}

.stApp input, .stApp textarea, [data-baseweb=input] input, [data-baseweb=base-input] input {{color:{fg}!important;-webkit-text-fill-color:{fg}!important;caret-color:{fg}!important;background:{panel}!important;}}
.stApp input::placeholder,.stApp textarea::placeholder {{color:{muted}!important;opacity:1!important;}}
[data-testid=stNumberInput] button,.stButton button,.stDownloadButton button,[data-testid=stFileUploaderDropzone] button {{background:{panel}!important;color:{fg}!important;border:1px solid {edge}!important;}}
[data-testid=stNumberInput] button svg,.stDownloadButton button svg,[data-baseweb=select] svg {{color:{fg}!important;fill:currentColor!important;}}
[data-testid=stFileUploaderDropzone] {{background:{panel}!important;color:{fg}!important;border:1px dashed {edge}!important;}}
[data-testid=stFileUploaderDropzone] small,[data-testid=stFileUploaderDropzone] span {{color:{fg}!important;}}
[data-baseweb=popover] [role=listbox], [data-baseweb=popover] [role=option] {{background:{panel}!important;color:{fg}!important;}}
[data-baseweb=popover] [role=option]:hover {{background:{edge}!important;}}
</style>""",unsafe_allow_html=True)
if page=='Project overview':
    st.markdown('<div class="hero"><div class="eyebrow">DATA SCIENCE / CREDIT RISK</div><h1>Credit risk analysis &amp; default prediction</h1><p>Comparative machine learning, statistical inference and interpretable risk estimation using the Home Credit application dataset.</p></div>',unsafe_allow_html=True)
    q=read('leaderboard.csv'); best=q.sort_values('cv_auc',ascending=False).iloc[0]
    a,b,c,e=st.columns(4); a.metric('Applications',f'{len(d):,}'); b.metric('Payment difficulties',f'{d.TARGET.mean():.2%}'); c.metric('Models evaluated',q.model.nunique()); e.metric('Best CV ROC-AUC',f'{best.cv_auc:.3f}')
    st.subheader('Research findings')
    a,b=st.columns([1,1.4])
    with a:
        z=d.TARGET.map({0:'No payment difficulties',1:'Payment difficulties'}).value_counts().rename_axis('Outcome').reset_index(name='Count'); chart(px.pie(z,names='Outcome',values='Count',hole=.65,title='Observed outcomes'))
    with b:
        chart(px.bar(q.drop_duplicates('model').sort_values('cv_auc'),x='cv_auc',y='model',orientation='h',title='Cross-validation performance'))
    st.info('Research objective: identify predictive patterns in payment difficulties and evaluate classification performance on held-out data.')
else:
    st.title(page)
    st.caption(section+' / Home Credit research project')
if page=='Project overview':
    pass
elif page=='Dataset summary':
    a,b,c,e=st.columns(4); a.metric('Applications',f'{len(d):,}'); b.metric('Payment difficulties',f'{d.TARGET.mean():.2%}'); c.metric('Original columns',d.shape[1]); e.metric('Models evaluated',read('leaderboard.csv').model.nunique())
    a,b=st.columns(2)
    with a:
        q=d.TARGET.map({0:'No payment difficulties',1:'Payment difficulties'}).value_counts().rename_axis('Outcome').reset_index(name='Count'); chart(px.pie(q,names='Outcome',values='Count',hole=.68,title='Target distribution'))
    with b:
        q=read('leaderboard.csv').drop_duplicates('model').sort_values('cv_auc'); chart(px.bar(q,x='cv_auc',y='model',orientation='h',title='Model comparison: CV ROC-AUC'))
    if st.toggle('Play animated age-band chart',value=False):
        z=d[['DAYS_BIRTH','TARGET']].copy(); z['Age band']=(np.floor(-z.DAYS_BIRTH/365.25/10)*10).astype(int).astype(str)+'s'; z['Outcome']=z.TARGET.map({0:'No difficulties',1:'Payment difficulties'}); z=z.groupby(['Age band','Outcome']).size().reset_index(name='Count'); chart(px.bar(z,x='Outcome',y='Count',color='Outcome',animation_frame='Age band',range_y=[0,int(z.Count.max()*1.1)],title='Explore outcomes across age bands'))
    st.info(f'Always predicting class 0 would achieve {1-d.TARGET.mean():.2%} accuracy but zero class-1 recall.')
elif page=='Exploratory analysis':
    c=st.selectbox('Explore a category',cats); vals=st.multiselect('Filter categories',sorted(d[c].dropna().unique()),default=[]); q=d[d[c].isin(vals)] if vals else d
    g=q.groupby(c,dropna=False).TARGET.agg(rate='mean',count='size').reset_index(); chart(px.bar(g,x=c,y='rate',color='rate',hover_data=['count'],title='Payment difficulty rate by category')); st.dataframe(q.head(500),use_container_width=True); download(g,'category_risk.csv')
elif page=='Data quality':
    n=st.slider('Number of missing-value features',5,100,25); q=d.isna().mean().mul(100).nlargest(n).rename_axis('feature').reset_index(name='missing_pct'); chart(px.bar(q,x='missing_pct',y='feature',orientation='h',title='Missing values by feature'))
    st.metric('Employment sentinel records',int(d.DAYS_EMPLOYED.eq(365243).sum())); c=st.selectbox('Outlier investigation',['AMT_INCOME_TOTAL','AMT_CREDIT']); x=d[c].dropna(); lo,hi=x.quantile([.25,.75]); st.metric('IQR outliers',int(((x<lo-1.5*(hi-lo))|(x>hi+1.5*(hi-lo))).sum())); chart(px.box(d.sample(min(15000,len(d)),random_state=42),y=c,title='Outlier distribution (sample)'))
elif page=='Statistical analysis':
    c=st.selectbox('Numeric feature',nums,index=nums.index('AMT_INCOME_TOTAL')); q=d[[c,'TARGET']].dropna().sample(min(20000,d[[c,'TARGET']].dropna().shape[0]),random_state=42); q['TARGET']=q.TARGET.astype(str); chart(px.histogram(q,x=c,color='TARGET',barmode='overlay',opacity=.65,histnorm='probability density',title='Distribution by outcome (sample)'))
    corr=read('correlations.csv'); corr.columns=['feature','correlation']; corr=corr[corr.feature!='TARGET']; top=corr.assign(abs_corr=corr.correlation.abs()).nlargest(12,'abs_corr'); chart(px.bar(top,x='correlation',y='feature',orientation='h',title='Strongest training correlations')); features=[c for c in top.feature if c in d]; chart(px.imshow(d[features].corr(),color_continuous_scale='RdBu_r',zmin=-1,zmax=1,title='Correlation heatmap • descriptive full dataset')); st.subheader('Statistical tests • saved training results'); st.dataframe(read('tests.csv'),use_container_width=True)
elif page=='Feature engineering':
    a,b=st.columns(2); income=a.number_input('Annual income',min_value=1.,value=180000.); credit=b.number_input('Credit amount',min_value=1.,value=450000.); annuity=a.number_input('Annuity',min_value=0.,value=25000.); goods=b.number_input('Goods price',min_value=1.,value=400000.); family=a.number_input('Family members',1,20,2); age=b.slider('Age',18,75,35); emp=a.number_input('Employment years',0,max(1,age-18),min(5,age-18),disabled=age==18)
    for col,(label,value) in zip(st.columns(3),[('Credit / income',credit/income),('Annuity / income',annuity/income),('Credit / goods',credit/goods)]): col.metric(label,f'{value:.2f}')
    for col,(label,value) in zip(st.columns(3),[('Income / person',income/family),('Employment / age',emp/age),('Annuity / credit',annuity/credit)]): col.metric(label,f'{value:.2f}')
    st.caption('These six ratios correspond to the engineered features in the existing pipeline.')
elif page=='Model comparison':
    q=read('leaderboard.csv'); best=q.drop_duplicates('model').sort_values('cv_auc',ascending=False); st.success('Highest CV ROC-AUC: '+best.iloc[0].model); chart(px.bar(best,x='model',y='cv_auc',error_y='cv_std',title='Five-fold ROC-AUC leaderboard')); st.dataframe(q,use_container_width=True); download(q,'leaderboard.csv'); curve=st.selectbox('Curve',['ROC','PR']); selected=st.multiselect('Compare models',best.model.tolist(),default=best.model.tolist()); z=read('curves.csv'); z=z[(z.curve==curve)&z.model.isin(selected)]; z=pd.concat([g.iloc[np.linspace(0,len(g)-1,min(len(g),1800),dtype=int)] for _,g in z.groupby('model')],ignore_index=True) if not z.empty else z; chart(px.line(z,x='x',y='y',color='model',labels={'x':'False positive rate' if curve=='ROC' else 'Recall','y':'True positive rate' if curve=='ROC' else 'Precision'},title=curve+' comparison (display downsampled)'))
elif page=='Evaluation and OLS':
    q=read('leaderboard.csv'); name=st.selectbox('Model',q.model.unique()); z=q[q.model==name]; choice=st.selectbox('Threshold',['Default 0.50','Validation-tuned']); row=z.iloc[0 if choice.startswith('Default') else -1]; cols=st.columns(4)
    for col,k in zip(cols,['threshold','precision','recall','f1']): col.metric(k.title(),f'{row[k]:.3f}')
    chart(px.bar(z.assign(setting=['Default','Tuned'] if len(z)==2 else z.threshold.astype(str)),x='setting',y=['precision','recall','f1'],barmode='group',title='Threshold trade-offs on held-out test')); st.dataframe(z,use_container_width=True)
    errors=read(name.replace(' ','_')+'_errors.csv'); cm=errors.iloc[0 if choice.startswith('Default') else -1]; chart(px.imshow([[int(cm.tn),int(cm.fp)],[int(cm.fn),int(cm.tp)]],x=['Predicted 0','Predicted 1'],y=['Actual 0','Actual 1'],text_auto=True,color_continuous_scale='Blues',title='Held-out confusion matrix')); st.caption(f'False negatives: {int(cm.fn):,}; false positives: {int(cm.fp):,}. Threshold selection trades missed cases against false alerts.')
    o=read('ols.csv'); st.metric('OLS predictions outside [0,1]',f'{((o.prediction<0)|(o.prediction>1)).mean():.2%}'); chart(px.scatter(o.sample(min(5000,len(o)),random_state=42),x='prediction',y='residual',title='OLS residual diagnostic (sample)'))
elif page=='Applicant prediction':
    st.caption('Educational what-if simulation using an existing applicant profile; not a real lending decision.')
    try:
        m,t=model(); mode=st.selectbox('Input mode',['What-if profile','Upload CSV']); x=None
        if mode=='What-if profile':
            idx=st.number_input('Example row',0,len(d)-1,0); x=d.iloc[[idx]].drop(columns=['TARGET','SK_ID_CURR']).copy(); a,b=st.columns(2)
            for i,(c,label) in enumerate([('AMT_INCOME_TOTAL','Annual income'),('AMT_CREDIT','Credit amount'),('AMT_ANNUITY','Annuity'),('AMT_GOODS_PRICE','Goods price')]):
                val=x[c].iloc[0]; x[c]=[ (a if i%2==0 else b).number_input(label,min_value=0.,value=float(val) if pd.notna(val) else 0.) ]
        else:
            f=st.file_uploader('Complete original-feature CSV',type='csv'); x=pd.read_csv(f).drop(columns=['TARGET','SK_ID_CURR'],errors='ignore') if f else None
        cut=st.slider('Decision threshold',0.,1.,float(t),.01)
        if x is not None and st.toggle('Live risk meter',value=True):
            q=predict_batch(m,x,d,cut); p=q.estimated_risk.to_numpy()
            if len(p)==1:
                chart(go.Figure(go.Indicator(mode='gauge+number',value=float(p[0])*100,number={'suffix':'%'},title={'text':'Estimated payment difficulty risk'},gauge={'axis':{'range':[0,100]},'bar':{'color':'#7664db'},'threshold':{'line':{'color':fg,'width':4},'value':cut*100}}))); 
                if p[0]>=cut:
                    st.warning('Estimated score exceeds the selected threshold.')
                else:
                    st.success('Estimated score is below the selected threshold; repayment is not guaranteed.')
            st.dataframe(q); download(q,'predictions.csv'); st.caption('Scores may not be calibrated probabilities, especially for class-weighted models.')
    except Exception as e:
        st.error(f'Prediction page error: {type(e).__name__}: {e}')
elif page=='Model interpretation':
    files=sorted(R.glob('*_odds.csv')); f=st.selectbox('Logistic model',files,format_func=lambda p:p.stem.replace('_',' ')); q=pd.read_csv(f); n=st.slider('Features to display',5,30,15); z=q.assign(magnitude=q.coefficient.abs()).nlargest(n,'magnitude'); chart(px.bar(z,x='coefficient',y='feature',color='coefficient',orientation='h',hover_data=['odds_ratio'],title='Largest absolute coefficients')); st.dataframe(q,use_container_width=True); st.caption('Odds ratios describe a one-unit increase in the transformed feature, holding others fixed; not causal effects.')
else:
    for f in sorted(R.glob('*.csv')):
        st.download_button('↓ '+f.name,f.read_bytes(),f.name,mime='text/csv',key=f.name)
st.divider(); st.caption('TRUST ISSUES / Research prototype • University data science project. Not a lending decision tool.')
