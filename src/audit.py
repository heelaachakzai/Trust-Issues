from src.train import ROOT, load, Clean
import pandas as pd, zipfile
from sklearn.model_selection import train_test_split

def run():
 d=load(); assert d.shape==(307511,122)
 with zipfile.ZipFile(ROOT/'data/home-credit-default-risk.zip') as z:
  t=pd.read_csv(z.open(next(n for n in z.namelist() if n.split('/')[-1]=='application_test.csv' and '__MACOSX' not in n)))
 assert t.shape==(48744,121)
 a,b=train_test_split(d,test_size=.2,stratify=d.TARGET,random_state=42)
 a,v=train_test_split(a,test_size=.25,stratify=a.TARGET,random_state=42)
 cols=d.columns.drop(['TARGET','SK_ID_CURR']); clean=Clean().fit(a[cols]); out=ROOT/'data/processed'; out.mkdir(exist_ok=True)
 for name,frame in [('train',a),('validation',v),('test',b),('inference',t)]:
  x=clean.transform(frame[cols]); x.insert(0,'SK_ID_CURR',frame.SK_ID_CURR)
  if 'TARGET' in frame: x['TARGET']=frame.TARGET
  x.to_csv(out/(name+'.csv.gz'),index=False)
 print('Verified shapes and exported structurally cleaned splits; imputation remains inside model pipeline.')
if __name__=='__main__': run()
