import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import experimentos as E
d = E.df.copy()
unica = ~d.duplicated(['HUELLA','MI'], keep=False)
num = [c for c in d.columns if c not in E.CAT + ['ID_REGISTRO','FECHA','TARGET','SET','HUELLA','MES','MI']]
u = d.loc[unica, ['HUELLA','MI','TARGET','ID_REGISTRO'] + num]
def pares(k):
    b = u[['HUELLA','MI'] + num].copy(); b['MI'] -= k
    return b.rename(columns={c: f'{c}_n{k}' for c in num})
p = u.merge(pares(1), on=['HUELLA','MI']).merge(pares(2), on=['HUELLA','MI'])
for c in num:
    p[f'D21_{c}'] = p[f'{c}_n2'] - p[f'{c}_n1']; p[f'D10_{c}'] = p[f'{c}_n1'] - p[c]
F = [c for c in p.columns if c.startswith(('D21_','D10_')) or c.endswith(('_n1','_n2'))]
P = dict(objective='binary', learning_rate=.05, num_leaves=31, min_child_samples=100, feature_fraction=.8, verbose=-1, num_threads=16, seed=0)
a = p[p.MI.isin([0,1])]
m = lgb.train(P, lgb.Dataset(a[F], a.TARGET), 400)
imp = pd.Series(m.feature_importance('gain'), F).sort_values(ascending=False)
print('Variables que "definen" el TARGET (ganancia):'); print((imp/imp.sum()).head(8).round(3).to_string())
# validación cruzada mayo<->junio
for mt, me in ((0,1),(1,0)):
    mm = lgb.train(P, lgb.Dataset(p[p.MI==mt][F], p[p.MI==mt].TARGET), 400)
    s = p[p.MI==me]; print('lead entrenado %d -> evaluado %d: AUC %.4f' % (mt, me, roc_auc_score(s.TARGET, mm.predict(s[F]))))
j = p[p.MI==2].copy(); j['REC'] = m.predict(j[F])
print('\nJULIO (t+1=ago, t+2=sep): AUC reconstrucción vs TARGET dado: %.4f  n=%d' % (roc_auc_score(j.TARGET, j.REC), len(j)))
j['REC1'] = (j.REC > .5).astype(int)
print(pd.crosstab(j.TARGET, j.REC1, margins=True))
# ¿los positivos 'extra' de julio son los que desembolsan en septiembre (TARGET de agosto = 1)?
ag = u[u.MI==3][['HUELLA','TARGET']].rename(columns={'TARGET':'T_AGO'})
j = j.merge(ag, on='HUELLA', how='left')
print('\nTasa de TARGET agosto=1 según celda (TARGET julio dado, reconstrucción):')
print(j.groupby(['TARGET','REC1']).T_AGO.agg(['mean','size']).round(3))
for mo in (0,1):
    s = p[p.MI==mo]; r = (m.predict(s[F])>.5).astype(int)
    print('mes', mo, 'dado=1 & rec=0: %d | dado=0 & rec=1: %d | n=%d' % (((s.TARGET==1)&(r==0)).sum(), ((s.TARGET==0)&(r==1)).sum(), len(s)))
j[['ID_REGISTRO','TARGET','REC','T_AGO']].to_parquet(E.OUT/'julio_reconstruido.parquet', index=False)
