"""Otras formas de combinar los componentes de envio29 en agosto honesto (vie 4 dic, madrugada):
  1) promedio de logits (con los mismos pesos) en vez de promedio de rangos
  2) stacking: LGB chico sobre los rangos de los 5 componentes + psale, nuevo, MESES_PENDIENTES_MAX; se entrena en una mitad de
     clientes (h0) y se evalúa en la otra (h1), y al revés. Mide si hay interacciones que la mezcla lineal no aprovecha.
OJO: los cambios de pesos ya fallaron 3 veces en el público; esto solo vale si la ganancia es grande y estable.
Correr desde la raíz del proyecto: python analisis/stacking.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.special import logit
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS

tr = L.tr.copy(); cols = E.SEL + D1COLS
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
W = dict(xgb=1, cat_todas=2, prof=1, l127=4, tabicl=6)
P = {k: prob(f'oofL_{k}_fs_completo') for k in ('xgb', 'cat_todas', 'prof', 'l127')}
P['tabicl'] = np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0)
b = auc3(sum(w * rk(P[k]) for k, w in W.items()) / 14)
print('envio29 por rangos %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
lg = auc3(sum(w * logit(np.clip(P[k], 1e-6, 1 - 1e-6)) for k, w in W.items()) / 14)
print('promedio de logits %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)' % (lg[0], *(lg - b)))
pr = auc3(sum(w * P[k] for k, w in W.items()) / 14)
print('promedio de probabilidades %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)' % (pr[0], *(pr - b)))

Z = pd.DataFrame({k: rk(v) for k, v in P.items()})
Z['mezcla'] = sum(w * Z[k] for k, w in W.items()) / 14
for c in ('psale', 'nuevo', 'MESES_PENDIENTES_MAX', 'D1_SALCAP_TOT_RCC', 'NROENT_TOT_RCC'):
    Z[c] = tr.loc[ev, c].values
LP = dict(objective='binary', learning_rate=.02, num_leaves=7, min_child_samples=400, feature_fraction=.8, bagging_fraction=.8,
          bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=16)
for n_it in (150, 300, 600):
    out = np.zeros(len(ev))
    for k in (0, 1):
        m = [lgb.train({**LP, 'seed': s}, lgb.Dataset(Z[h == k], yv[h == k]), n_it) for s in (42, 7, 2026)]
        out[h != k] = np.mean([mm.predict(Z[h != k]) for mm in m], 0)
    r = np.array([roc_auc_score(yv[h == 1], out[h == 1]), roc_auc_score(yv[h == 0], out[h == 0])])
    print('stacking %d its: h1 (entrenado en h0) %.5f dif %+.5f | h0 (entrenado en h1) %.5f dif %+.5f' % (
        n_it, r[0], r[0] - b[2], r[1], r[1] - b[1]))
