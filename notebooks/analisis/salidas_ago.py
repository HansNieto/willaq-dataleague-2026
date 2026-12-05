"""Cuánto pesan en agosto los clientes que salen de la base en septiembre (no están en el test), con la mezcla de envio24.
Sirve para decidir si vale la pena un modelo de 'salida'. Correr desde la raíz del proyecto: python analisis/salidas_ago.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
tab = rk((2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
m = (sum(w * rk(prob(f'oofL_{k}_completo')) for k, w in W.items()) + 3 * tab) / 11
s = tr.SALE1[ev].values; ok = np.isfinite(s); sal = s == 1
print('agosto: %d filas, %.1f%% salen en sep. TARGET: salen %.3f, se quedan %.3f; %.0f%% de los positivos salen' % (
    len(ev), 100 * sal[ok].mean(), yv[sal].mean(), yv[ok & ~sal].mean(), 100 * yv[sal].sum() / yv[ok].sum()))
print('AUC mezcla envio24: total %.5f | dentro de los que se quedan %.5f | dentro de los que salen %.5f' % (
    roc_auc_score(yv, m), roc_auc_score(yv[ok & ~sal], m[ok & ~sal]), roc_auc_score(yv[sal], m[sal])))
print('la mezcla separa a los que salen con AUC %.4f' % roc_auc_score(sal[ok], m[ok]))
for w in (0.05, 0.1, 0.2, 0.4):
    o = m + w * np.where(ok, s, 0)
    print('  oráculo (sabiendo quién sale) +%.2f: %.5f' % (w, roc_auc_score(yv, o)))
