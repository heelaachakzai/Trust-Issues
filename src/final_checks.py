from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.exceptions import ConvergenceWarning
import warnings
from src.train_revised import load, Clean
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports_revised'
def predict_batch(model,x,d,cut):
    expected=d.drop(columns=['TARGET','SK_ID_CURR']); x=x.drop(columns=['TARGET','SK_ID_CURR'],errors='ignore')
    missing=expected.columns.difference(x.columns)
    if len(missing): raise ValueError('Missing input columns: '+', '.join(missing))
    if x.empty: raise ValueError('Input CSV contains no applicants.')
    x=x.loc[:,expected.columns].copy()
    for c in expected.select_dtypes(include='number'): x[c]=pd.to_numeric(x[c],errors='raise')
    for c in expected.select_dtypes(exclude='number'): x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    p=model.predict_proba(x)[:,1]
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid model scores')
    return pd.DataFrame({'estimated_risk':p,'above_threshold':p>=cut})
def verify_matrices():
    rows=[]
    for _,r in pd.read_csv(R/'leaderboard.csv').iterrows():
        z=pd.read_csv(R/(r.model.replace(' ','_')+'_errors.csv')); c=z.iloc[np.argmin(abs(z.threshold-r.threshold))]; tn,fp,fn,tp=[int(c[k]) for k in ['tn','fp','fn','tp']]; assert np.isclose(c.threshold,r.threshold); assert tn+fp+fn+tp==61503
        assert np.allclose([tp/max(tp+fp,1),tp/max(tp+fn,1),2*tp/max(2*tp+fp+fn,1)],[r.precision,r.recall,r.f1]); rows.append(dict(model=r.model,threshold=r.threshold,total=tn+fp+fn+tp,status='PASS'))
    pd.DataFrame(rows).to_csv(R/'confusion_verification.csv',index=False)
def run():
    d=load(); a,t=train_test_split(d,test_size=.2,stratify=d.TARGET,random_state=42); a,v=train_test_split(a,test_size=.25,stratify=a.TARGET,random_state=42)
    cols=['AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY','AMT_GOODS_PRICE','DAYS_BIRTH','EXT_SOURCE_2','EXT_SOURCE_3']; imp=SimpleImputer(strategy='median'); scale=StandardScaler(); X=scale.fit_transform(imp.fit_transform(a[cols])); V=scale.transform(imp.transform(v[cols])); y=a.TARGET.to_numpy(); rows=[]
    for label,Z in [('baseline',X),('injected_outlier',X.copy())]:
        if label!='baseline': Z[0,0]=1000; Z[0,1]=1000
        m=LinearRegression().fit(Z,y); p=m.predict(V); rows.append(dict(experiment=label,validation_mse=mean_squared_error(v.TARGET,p),outside_fraction=((p<0)|(p>1)).mean(),intercept=m.intercept_,**dict(zip(cols,m.coef_))))
    pd.DataFrame(rows).to_csv(R/'ols_multivariate.csv',index=False)
    rows=[]
    for c in a.columns[a.isna().any()]:
        flag=a[c].isna(); tab=pd.crosstab(flag,a.TARGET); p=chi2_contingency(tab)[1] if tab.shape==(2,2) else np.nan
        rows.append(dict(feature=c,missing_fraction=flag.mean(),missing_default_rate=a.loc[flag,'TARGET'].mean(),observed_default_rate=a.loc[~flag,'TARGET'].mean(),p=p))
    q=pd.DataFrame(rows); q['bonferroni_p']=(q.p*len(q)).clip(upper=1); q.to_csv(R/'missingness_detailed.csv',index=False)
    pd.DataFrame({'owns_car':a.FLAG_OWN_CAR,'missing_car_age':a.OWN_CAR_AGE.isna()}).groupby('owns_car').missing_car_age.agg(['size','mean']).to_csv(R/'structural_missingness.csv')
    verify_matrices(); print('Analysis and confusion checks saved.')
def batch_test():
    import joblib, __main__
    __main__.Clean=Clean
    d=load(); m,cut=joblib.load(R/'best.joblib'); x=d.head(10); q=predict_batch(m,x,d,cut); assert len(q)==10; assert np.allclose(q.estimated_risk,[predict_batch(m,x.iloc[[i]],d,cut).estimated_risk.iloc[0] for i in range(10)]); q.to_csv(R/'batch_test.csv',index=False)
    for bad in [x.iloc[:0],x.drop(columns=['AMT_CREDIT'])]:
        try: predict_batch(m,bad,d,cut)
        except ValueError: pass
        else: raise AssertionError('Invalid input accepted')
    print('Batch prediction PASS')
def lasso_test():
    from sklearn.compose import ColumnTransformer,make_column_selector
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from src.frequency import FrequencyEncoder,high_columns,low_columns
    d=load(); X=d.drop(columns=['TARGET','SK_ID_CURR']); a,t,b,u=train_test_split(X,d.TARGET,test_size=.2,stratify=d.TARGET,random_state=42); a,v,b,w=train_test_split(a,b,test_size=.25,stratify=b,random_state=42)
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),make_column_selector(dtype_include=np.number)),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',min_frequency=100,sparse_output=False))]),low_columns),('high',FrequencyEncoder(),high_columns)])
    m=Pipeline([('clean',Clean()),('pre',pre),('model',LogisticRegression(penalty='l1',solver='liblinear',class_weight='balanced',C=.01,max_iter=2000))]);
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always'); m.fit(a,b)
    est=m.named_steps['model']; n=int(est.n_iter_.max()); warn=any(issubclass(z.category,ConvergenceWarning) for z in ws); pd.DataFrame([dict(iterations=n,max_iter=2000,warning=warn,converged=not warn and n<2000,sklearn_version=__import__('sklearn').__version__)]).to_csv(R/'lasso_convergence.csv',index=False); print('Lasso diagnostic saved; existing model unchanged.')
if __name__=='__main__':
    import sys
    {'analysis':run,'batch':batch_test,'lasso':lasso_test}[sys.argv[1] if len(sys.argv)>1 else 'analysis']()
