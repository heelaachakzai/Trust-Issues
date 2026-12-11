from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from src.train_revised import load

def run():
    root=Path(__file__).resolve().parents[1]; out=root/'reports_revised'; d=load(); a,t=train_test_split(d,test_size=.2,stratify=d.TARGET,random_state=42); a,v=train_test_split(a,test_size=.25,stratify=a.TARGET,random_state=42)
    rows=[]
    for c in a.columns[a.isna().any()]:
        flag=a[c].isna(); tab=pd.crosstab(flag,a.TARGET); p=chi2_contingency(tab)[1] if tab.shape==(2,2) else np.nan
        rows.append((c,flag.mean(),p))
    pd.DataFrame(rows,columns=['feature','missing_fraction','target_association_p']).to_csv(out/'missingness_associations.csv',index=False)
    corr=a.select_dtypes('number').drop(columns=['TARGET','SK_ID_CURR']).corr(); pairs=corr.where(np.triu(np.ones(corr.shape),1).astype(bool)).stack().rename('correlation').reset_index(); pairs[pairs.correlation.abs()>=.8].to_csv(out/'multicollinearity.csv',index=False)
    import matplotlib.pyplot as plt
    for c in ['AMT_INCOME_TOTAL','AMT_CREDIT']:
        fig,ax=plt.subplots();
        for k in [0,1]: np.log1p(a.loc[a.TARGET==k,c].dropna()).sample(n=5000,random_state=42).plot.kde(ax=ax,label=str(k))
        ax.legend(title='TARGET'); ax.set_xlabel('log1p '+c); fig.savefig(out/(c+'_kde.png')); plt.close(fig)
    # Controlled univariate OLS sensitivity, not a refit of the classifier.
    x=np.log1p(a.AMT_INCOME_TOTAL.to_numpy()); y=a.TARGET.to_numpy(); coef=np.polyfit(x,y,1); xx=x.copy(); xx[0]=xx.max()*10; changed=np.polyfit(xx,y,1)
    pd.DataFrame([coef,changed],index=['baseline','injected_extreme'],columns=['slope','intercept']).to_csv(out/'ols_sensitivity.csv')
    print('Supplemental analysis saved. Missingness association does not prove MCAR or MAR.')
if __name__=='__main__': run()
