"""¿Suman más semillas de TabICL (5000/mes) a la mezcla de envio16? Agosto honesto (julio limpio).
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

t10 = prob('oofL_tabicl_ctx10000_s42_rec')
t5 = {s: prob(f'oofL_tabicl_ctx5000_s{s}_rec') for s in (42, 7, 2026, 1, 99, 123)}
T = {'envio16 (10k x2 + 5k s7,s2026)': (2 * t10 + t5[7] + t5[2026]) / 4,
     '+ 5k s1,s99,s123': (2 * t10 + t5[7] + t5[2026] + t5[1] + t5[99] + t5[123]) / 7,
     '+ 5k s1,s99,s123,s42': (2 * t10 + sum(t5.values())) / 8,
     'solo 5k x6': sum(t5.values()) / 6}
R = {'xgb_d1': rk(prob('oofL_xgb_d1x3_rec')), 'cat_d1': rk(prob('oofL_cat_d1_rec')),
     'prof300': rk((prob('oofL_lgbprof200_d1_rec') + prob('oofL_lgbprof400_d1_rec')) / 2),
     'l127': rk(prob('oofL_lgb127_400_d1_rec'))}
B = dict(xgb_d1=1, cat_d1=2, prof300=1, l127=4)
mez = lambda tab, wt: (sum(v * R[k] for k, v in B.items()) + wt * rk(tab)) / (sum(B.values()) + wt)
base = auc3(mez(T['envio16 (10k x2 + 5k s7,s2026)'], 3))
print('envio16 (TabICL peso 3): %.4f  h0 %.4f  h1 %.4f\n' % base)
for n, p in T.items():
    print('%-32s solo %.4f |' % (n, roc_auc_score(yv, p)), '  '.join(
        'peso %d %+.4f (%+.4f/%+.4f)' % ((wt,) + tuple(np.subtract(auc3(mez(p, wt)), base))) for wt in (3, 4, 5, 6)))
