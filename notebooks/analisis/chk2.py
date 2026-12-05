import sys; sys.path.insert(0,'.')
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
import experimentos as E
d=E.df; tr=d[d.SET=='train'].copy()
tr['p']=pd.read_parquet(E.OUT/'oof_xgb_optuna_bag3.parquet').p
u=~tr.duplicated(['HUELLA','MI'],keep=False)
prev=tr.loc[u,['HUELLA','MI','TARGET']].copy(); prev['MI']+=1; prev=prev.rename(columns={'TARGET':'L1'})
tr=tr.reset_index().merge(prev,on=['HUELLA','MI'],how='left')
for m,n in ((1,'jun'),(2,'jul'),(3,'ago')):
    s=tr[tr.MI==m]; r=s.p.rank(pct=True)
    l=s.L1.fillna(-1)
    out=[n,'modelo %.4f'%roc_auc_score(s.TARGET,s.p)]
    for w in (.1,.25,.5):
        out.append('w%.2f %.4f'%(w,roc_auc_score(s.TARGET,r+w*(l==1)-w*0.3*(l==0))))
    out.append('solo L1 %.4f'%roc_auc_score(s.TARGET,l))
    print(*out)
