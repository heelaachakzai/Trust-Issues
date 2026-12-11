from pathlib import Path
import zipfile, numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, log_loss, brier_score_loss, roc_curve, precision_recall_curve
from sklearn.base import BaseEstimator, TransformerMixin
ROOT=Path(__file__).resolve().parents[1]
class Clean(BaseEstimator,TransformerMixin):
 def fit(self,X,y=None):
  self.keep_=X.columns[X.isna().mean()<.75].tolist(); return self
 def transform(self,X):
  X=X.copy(); X['DAYS_EMPLOYED_ANOM']=(X.DAYS_EMPLOYED==365243).astype(int); X['DAYS_EMPLOYED']=X.DAYS_EMPLOYED.replace(365243,np.nan)
  for c in ['DAYS_BIRTH','DAYS_EMPLOYED','DAYS_ID_PUBLISH']: X[c]=-X[c]/365.25
  X['CODE_GENDER']=X.CODE_GENDER.replace('XNA',np.nan)
  for name,a,b in [('CREDIT_INCOME','AMT_CREDIT','AMT_INCOME_TOTAL'),('ANNUITY_INCOME','AMT_ANNUITY','AMT_INCOME_TOTAL'),('CREDIT_GOODS','AMT_CREDIT','AMT_GOODS_PRICE'),('INCOME_PERSON','AMT_INCOME_TOTAL','CNT_FAM_MEMBERS'),('EMPLOYMENT_AGE','DAYS_EMPLOYED','DAYS_BIRTH'),('ANNUITY_CREDIT','AMT_ANNUITY','AMT_CREDIT')]: X[name]=X[a]/X[b].replace(0,np.nan)
  for c in ['AMT_INCOME_TOTAL','AMT_CREDIT']: X[c]=np.log1p(X[c].clip(lower=0))
  return X.replace([np.inf,-np.inf],np.nan).drop(columns=[c for c in X if c not in self.keep_ and c not in ['DAYS_EMPLOYED_ANOM','CREDIT_INCOME','ANNUITY_INCOME','CREDIT_GOODS','INCOME_PERSON','EMPLOYMENT_AGE','ANNUITY_CREDIT']])
def load():
 p=ROOT/'data'/'application_train.csv'
 if p.exists(): return pd.read_csv(p)
 with zipfile.ZipFile(ROOT/'data'/'home-credit-default-risk.zip') as z: return pd.read_csv(z.open(next(n for n in z.namelist() if n.split('/')[-1]=='application_train.csv' and '__MACOSX' not in n)))
def run():
 d=load(); assert d.shape==(307511,122); out=ROOT/'reports_revised'; out.mkdir(exist_ok=True)
 X=d.drop(columns=['TARGET','SK_ID_CURR']); y=d.TARGET
 a,t,b,u=train_test_split(X,y,test_size=.2,stratify=y,random_state=42); a,v,b,w=train_test_split(a,b,test_size=.25,stratify=b,random_state=42)
 pd.DataFrame({'missing_pct':a.isna().mean()*100}).sort_values('missing_pct',ascending=False).to_csv(out/'missing.csv')
 pd.concat([a,b],axis=1).select_dtypes('number').corr()['TARGET'].sort_values().to_csv(out/'correlations.csv')
 from scipy.stats import chi2_contingency, mannwhitneyu
 tests=[]
 for c in ['CODE_GENDER','NAME_CONTRACT_TYPE','NAME_EDUCATION_TYPE']:
  stat,p,*_=chi2_contingency(pd.crosstab(a[c],b)); tests.append([c,'chi-square',stat,p])
 for c in ['AMT_INCOME_TOTAL','AMT_CREDIT']:
  stat,p=mannwhitneyu(a.loc[b==0,c].dropna(),a.loc[b==1,c].dropna()); tests.append([c,'Mann-Whitney',stat,p])
 pd.DataFrame(tests,columns=['feature','test','statistic','p']).to_csv(out/'tests.csv',index=False)
 from sklearn.compose import make_column_selector
 from src.frequency import FrequencyEncoder, high_columns, low_columns
 pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),make_column_selector(dtype_include=np.number)),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',min_frequency=100,sparse_output=False))]),low_columns),('high',FrequencyEncoder(),high_columns)])
 def pipe(m): return Pipeline([('clean',Clean()),('pre',pre),('model',m)])
 ols=pipe(LinearRegression()); ols.fit(a,b); pred=ols.predict(v); pd.DataFrame({'prediction':pred,'residual':w.to_numpy()-pred}).to_csv(out/'ols.csv',index=False)
 models={'Vanilla logistic':(LogisticRegression(C=1e6,max_iter=500),{}),'Ridge balanced':(LogisticRegression(class_weight='balanced',max_iter=500),{'model__C':[.01,.1,1]}),'Lasso balanced':(LogisticRegression(penalty='l1',solver='liblinear',class_weight='balanced',max_iter=2000),{'model__C':[.01,.1,1]}),'Decision tree':(DecisionTreeClassifier(max_depth=5,class_weight='balanced',random_state=42),{}),'Random forest':(RandomForestClassifier(n_estimators=100,max_depth=12,n_jobs=2,class_weight='balanced',random_state=42),{}),'Gradient boosting':(HistGradientBoostingClassifier(max_iter=100,random_state=42),{})}
 cv=StratifiedKFold(5,shuffle=True,random_state=42); rows=[]; curves=[]; best=-1
 for name,(m,params) in models.items():
  print(name,flush=True); search=GridSearchCV(pipe(m),params,scoring='roc_auc',cv=cv,n_jobs=1); search.fit(a,b); model=search.best_estimator_; pv=model.predict_proba(v)[:,1]; pt=model.predict_proba(t)[:,1]; p,r,th=precision_recall_curve(w,pv); threshold=float(th[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))]); score=roc_auc_score(u,pt)
  from sklearn.metrics import confusion_matrix
  pd.DataFrame([dict(threshold=cut,tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1])) for cut in [.5,threshold] for cm in [confusion_matrix(u,pt>=cut)]]).to_csv(out/(name.replace(' ','_')+'_errors.csv'),index=False)
  for cut in [.5,threshold]:
   pr,re,f,_=precision_recall_fscore_support(u,pt>=cut,average='binary',zero_division=0); rows.append(dict(model=name,configuration=str(search.best_params_),cv_auc=search.best_score_,cv_std=search.cv_results_['std_test_score'][search.best_index_],test_auc=score,threshold=cut,precision=pr,recall=re,f1=f,log_loss=log_loss(u,pt),brier=brier_score_loss(u,pt)))
  fpr,tpr,_=roc_curve(u,pt); pr,re,_=precision_recall_curve(u,pt); curves.extend([pd.DataFrame({'model':name,'curve':'ROC','x':fpr,'y':tpr}),pd.DataFrame({'model':name,'curve':'PR','x':re,'y':pr})]); pd.DataFrame(rows).to_csv(out/'leaderboard.csv',index=False); pd.concat(curves).to_csv(out/'curves.csv',index=False)
  if search.best_score_>best: best=search.best_score_; joblib.dump((model,threshold),out/'best.joblib')
  if 'logistic' in name.lower() or 'Ridge' in name or 'Lasso' in name:
   pd.DataFrame({'feature':model.named_steps['pre'].get_feature_names_out(),'coefficient':model.named_steps['model'].coef_[0],'odds_ratio':np.exp(np.clip(model.named_steps['model'].coef_[0],-700,700))}).to_csv(out/(name.replace(' ','_')+'_odds.csv'),index=False)
if __name__=='__main__': run()
