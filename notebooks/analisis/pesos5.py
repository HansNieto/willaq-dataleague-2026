"""TabICL con más contexto y más semillas dentro de la mezcla de envio15. Agosto honesto (julio limpio).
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

t5 = [prob(f'oofL_tabicl_ctx5000_s{s}_rec') for s in (42, 7, 2026)]
t10 = prob('oofL_tabicl_ctx10000_s42_rec')
T = {'2500x3 (envio15)': prob('oofL_tabicl_rec'), '5000x3': sum(t5) / 3, '10000x1': t10,
     '5000x3 + 10000x1': (sum(t5) + 2 * t10) / 5}   # 10000 pesa doble: el doble de contexto
R = {'xgb_d1': rk(prob('oofL_xgb_d1x3_rec')), 'cat_d1': rk(prob('oofL_cat_d1_rec')),
     'prof300': rk((prob('oofL_lgbprof200_d1_rec') + prob('oofL_lgbprof400_d1_rec')) / 2),
     'l127': rk(prob('oofL_lgb127_400_d1_rec'))}
B = dict(xgb_d1=1, cat_d1=2, prof300=1, l127=4)
mez = lambda tab, wt: (sum(v * R[k] for k, v in B.items()) + wt * rk(tab)) / (sum(B.values()) + wt)
base = auc3(mez(T['2500x3 (envio15)'], 2))
print('envio15 (TabICL 2500x3, peso 2): %.4f  h0 %.4f  h1 %.4f\n' % base)
for n, p in T.items():
    print('%-18s solo %.4f |' % (n, roc_auc_score(yv, p)), '  '.join(
        'peso %d %+.4f (%+.4f/%+.4f)' % ((wt,) + tuple(np.subtract(auc3(mez(p, wt)), base))) for wt in (2, 3, 4)))
