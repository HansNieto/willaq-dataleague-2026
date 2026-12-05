"""Recetas candidatas para envio15 en agosto honesto (julio limpio) y si suman los modelos sin deltas.
Correr desde la raíz del proyecto."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))

R = {'xgb_d1': rk(prob('oofL_xgb_d1x3_rec')), 'lgb_d1': rk(prob('oofL_lgb_d1x3_rec')), 'cat_d1': rk(prob('oofL_cat_d1_rec')),
     'tabicl': rk(prob('oofL_tabicl_rec')), 'prof300': rk((prob('oofL_lgbprof200_d1_rec') + prob('oofL_lgbprof400_d1_rec')) / 2),
     'l127': rk(prob('oofL_lgb127_400_d1_rec')), 'lr02': rk(prob('oofL_prof_lr02_700_d1_rec')),
     'xgb_rec': rk(prob('oofL_xgb_rec')), 'lgb_rec': rk(prob('oofL_lgb_rec')), 'cat_rec': rk(prob('oofL_cat_rec'))}
mez = lambda w: sum(v * R[k] for k, v in w.items()) / sum(w.values())
REC = {'envio14': dict(xgb_d1=2, lgb_d1=1, cat_d1=2, tabicl=1, prof300=4),
       'A: 14 + 30% l127': None,
       'B: 1/0/2/2/1 + l127 4': dict(xgb_d1=1, cat_d1=2, tabicl=2, prof300=1, l127=4),
       'C: 2/1/2/2/1 + l127 2': dict(xgb_d1=2, lgb_d1=1, cat_d1=2, tabicl=2, prof300=1, l127=2),
       'D: 2/0/2/2/0 + l127 4': dict(xgb_d1=2, cat_d1=2, tabicl=2, l127=4),
       'E: B con lr02 en vez de prof': dict(xgb_d1=1, cat_d1=2, tabicl=2, lr02=1, l127=4)}
s14 = mez(REC['envio14']); base = auc3(s14)
for n, w in REC.items():
    s = 0.7 * s14 + 0.3 * R['l127'] if w is None else mez(w)
    t = auc3(s)
    print('%-30s %.4f  (%+.4f)  h0 %+.4f  h1 %+.4f' % (n, t[0], t[0] - base[0], t[1] - base[1], t[2] - base[2]))
sB = mez(REC['B: 1/0/2/2/1 + l127 4']); b = auc3(sB)
print('\nsobre B, sumar un modelo sin deltas:')
for k in ('xgb_rec', 'lgb_rec', 'cat_rec'):
    print('  %-8s' % k, '  '.join('a=%.1f %+.4f' % (a, auc3((1 - a) * sB + a * R[k])[0] - b[0]) for a in (.1, .2, .3)))
