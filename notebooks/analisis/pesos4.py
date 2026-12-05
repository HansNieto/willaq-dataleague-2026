"""¿Cuánto suma TabICL con más contexto a la mezcla de envio15? Agosto honesto (julio limpio).
Correr desde la raíz del proyecto."""
import sys, os, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))

R = {'xgb_d1': rk(prob('oofL_xgb_d1x3_rec')), 'cat_d1': rk(prob('oofL_cat_d1_rec')),
     'prof300': rk((prob('oofL_lgbprof200_d1_rec') + prob('oofL_lgbprof400_d1_rec')) / 2),
     'l127': rk(prob('oofL_lgb127_400_d1_rec')),
     'tab2500x3': rk(prob('oofL_tabicl_rec')), 'tab2500x1': rk(prob('oofL_tabicl_ctx2500_rec')),
     'tab5000x1': rk(prob('oofL_tabicl_ctx5000_rec'))}
for k in ('tab2500x3', 'tab2500x1', 'tab5000x1'):
    print('%-10s solo %.4f' % (k, roc_auc_score(yv, R[k])))
mez = lambda w: sum(v * R[k] for k, v in w.items()) / sum(w.values())
B = dict(xgb_d1=1, cat_d1=2, prof300=1, l127=4)
base = auc3(mez({**B, 'tab2500x3': 2}))
print('\nenvio15 (TabICL 2500x3, peso 2): %.4f  h0 %.4f  h1 %.4f' % base)
for t in ('tab2500x1', 'tab5000x1'):
    for wt in (1, 2, 3, 4):
        r = auc3(mez({**B, t: wt}))
        print('  %-10s peso %d: %.4f (%+.4f)  h0 %+.4f  h1 %+.4f' % (t, wt, r[0], r[0] - base[0], r[1] - base[1], r[2] - base[2]))
