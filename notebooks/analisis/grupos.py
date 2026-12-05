import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
d = E.df.copy()
unica = ~d.duplicated(['HUELLA','MI'], keep=False)
prev = d.loc[unica & (d.SET=='train'), ['HUELLA','MI','TARGET']].copy(); prev['MI'] += 1
prev = prev.rename(columns={'TARGET':'L1'})
vis = d.loc[unica, ['HUELLA','MI']].copy(); vis['MI'] += 1; vis['VISTO'] = 1
d = d.reset_index().merge(prev, on=['HUELLA','MI'], how='left').merge(vis, on=['HUELLA','MI'], how='left').set_index('index')
d.loc[~unica, ['L1','VISTO']] = np.nan
tr = d[d.SET=='train'].copy()
O = {k: pd.read_parquet(E.OUT/f'oof_{k}.parquet').p for k in ('xgb_optuna_bag3','lgb_optuna_bag3','cat_sel','tabicl')}
W = {'xgb_optuna_bag3':.3,'lgb_optuna_bag3':.3,'cat_sel':.2,'tabicl':.2}
tr['p'] = 0.0
for m in (1,2,3):
    i = tr.index[tr.MI==m]
    tr.loc[i,'p'] = sum(W[k]*O[k][i].rank(pct=True) for k in W)
# grupo: 0 = no enlazado (nuevo), 1 = enlazado con TARGET previo 0, 2 = enlazado con TARGET previo 1, 3 = huella duplicada
tr['G'] = np.select([tr.VISTO.isna() & unica[tr.index], tr.L1==0, tr.L1==1], [0,1,2], 3)
for m,n in ((1,'jun'),(2,'jul'),(3,'ago')):
    s = tr[tr.MI==m]
    print(n, 'AUC mezcla4 %.4f' % roc_auc_score(s.TARGET, s.p), '| por grupo (n, tasa, rank medio, AUC dentro):')
    for gq, gs in s.groupby('G'):
        print('   G%d n=%6d tasa=%.3f rank_medio=%.3f AUC_dentro=%.4f' % (gq, len(gs), gs.TARGET.mean(), gs.p.mean(), roc_auc_score(gs.TARGET, gs.p)))
# barrido de bonos por grupo (rank-space) evaluado en jun y jul
print('\nbono a nuevos (G0) / a previo=1 (G2) / a previo=0 (G1):')
res=[]
for b0 in (-.05,0,.03,.06,.1):
  for b1 in (-.06,-.03,0,.03):
    for b2 in (-.1,-.05,0,.05):
      r=[]
      for m in (1,2):
        s=tr[tr.MI==m]; sc=s.p+b0*(s.G==0)+b1*(s.G==1)+b2*(s.G==2)
        r.append(roc_auc_score(s.TARGET,sc))
      res.append((b0,b1,b2,*r,np.mean(r)))
R=pd.DataFrame(res,columns=['b_nuevo','b_prev0','b_prev1','jun','jul','media']).sort_values('media',ascending=False)
base=R[(R.b_nuevo==0)&(R.b_prev0==0)&(R.b_prev1==0)]
print(base.round(4).to_string(index=False)); print(R.head(8).round(4).to_string(index=False))
