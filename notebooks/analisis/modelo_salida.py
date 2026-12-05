"""Modelo de 'salida de la base' (el cliente no está el mes siguiente) para predecir el TARGET de agosto, en agosto honesto.
En agosto el 42% de los positivos sale de la base en septiembre, y dentro de ellos la mezcla de envio24 tiene AUC 0.536
(analisis/salidas_ago.py). La etiqueta de salida no usa el TARGET: se aprende con todas las filas de mayo-julio
(presencia en el mes siguiente; la de agosto sale del test de septiembre). Pruebas:
  1) AUC del modelo de salida en agosto.
  2) mezcla de envio24 + w x rango(P salida): w elegido en h0, reportado en h1.
  3) descomposición P(T) = P(sale) P(T | sale) + P(queda) P(T | queda), con LGB por grupo (julio 'completo').
Correr desde la raíz del proyecto: python analisis/modelo_salida.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; cols = E.SEL + D1COLS
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
LP = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
          bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
SEM = (42, 7, 2026)


def ajusta(filas, y, n=300):
    return np.mean([lgb.train({**LP, 'seed': s}, lgb.Dataset(tr.loc[filas, cols], y), n).predict(tr.loc[ev, cols]) for s in SEM], 0)


auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values

t0 = time.time()
a_s = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
f = E.OUT / 'oofL_salida.parquet'
if not f.exists():
    pd.Series(ajusta(a_s, tr.SALE1[a_s].astype(int).values), index=ev).rename('p').to_frame().to_parquet(f)
ps = prob('oofL_salida'); s = tr.SALE1[ev].values; ok = np.isfinite(s)
print('1) modelo de salida: AUC en agosto %.4f (la mezcla de envio24 lograba 0.6445)  %.0fs' % (roc_auc_score(s[ok], ps[ok]), time.time() - t0))

tab = rk((2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
m = (sum(w * rk(prob(f'oofL_{k}_completo')) for k, w in W.items()) + 3 * tab) / 11
b = auc3(m); print('   mezcla envio24 %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
print('2) mezcla + w x rango(P salida):')
for w in (0.02, 0.05, 0.1, 0.2):
    r = auc3(m + w * rk(ps)); print('   w=%.2f  %+.5f (h0 %+.5f, h1 %+.5f)' % (w, *(r - b)))

idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]
sal = tr.SALE1[a].values
pL = ajusta(a[sal == 1], Y[a[sal == 1]].astype(int).values)
pS = ajusta(a[sal == 0], Y[a[sal == 0]].astype(int).values)
dec = ps * pL + (1 - ps) * pS
pd.Series(dec, index=ev).rename('p').to_frame().to_parquet(E.OUT / 'oofL_descomp_completo.parquet')
base = auc3(prob('oofL_prof_completo'))
print('3) descomposición %.5f (h0 %.5f, h1 %.5f) | LGB prof completo solo %.5f  (%.0fs)' % (*auc3(dec), base[0], time.time() - t0))
print('   P(T|sale) dentro de los que salen: AUC %.4f (mezcla 0.536)' % roc_auc_score(yv[ok & (s == 1)], pL[ok & (s == 1)]))
for w in (1, 2, 4):
    r = auc3((11 * m + w * rk(dec)) / (11 + w)); print('   mezcla + descomposición peso %d: %+.5f (h0 %+.5f, h1 %+.5f)' % (w, *(r - b)))
