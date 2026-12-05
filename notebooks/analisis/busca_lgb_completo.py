"""Búsqueda al azar de hiperparámetros de LightGBM con julio 'completo', en agosto honesto.
Todo el ajuste anterior se hizo con julio 'rec' (sesgado). Rondas y configuración se eligen en la mitad h0 de los
clientes de agosto y se reportan en h1 (clientes que no se usaron para elegir). 1 semilla por configuración.
Correr desde la raíz del proyecto: python analisis/busca_lgb_completo.py [n_configuraciones]"""
import sys, os, time, json; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
da = lgb.Dataset(tr.loc[a, cols], ya, free_raw_data=False); Xe = tr.loc[ev, cols]
BASE = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
            bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16, seed=42)
rng = np.random.RandomState(0)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
CHK = list(range(100, 1501, 50))


def evalua(P, n_max):
    b = lgb.train(P, da, n_max); out = []
    for n in [c for c in CHK if c <= n_max]:
        p = b.predict(Xe, num_iteration=n)
        out.append((n, roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1]), roc_auc_score(yv, p)))
    return out


res = []
t0 = time.time()
r0 = evalua(BASE, 600); n0 = max(r0, key=lambda r: r[1])
print('base (prof 63 hojas): mejor en h0 con %d árboles: h0 %.5f h1 %.5f total %.5f | con 300: h1 %.5f' % (
    n0[0], n0[1], n0[2], n0[3], [r for r in r0 if r[0] == 300][0][2]), flush=True)
for i in range(N):
    P = {**BASE, 'num_leaves': int(rng.choice([15, 31, 63, 127, 255])), 'min_child_samples': int(rng.choice([20, 50, 100, 200, 400, 800])),
         'feature_fraction': float(rng.choice([.4, .5, .6, .7, .8, .9])), 'bagging_fraction': float(rng.choice([.6, .7, .8, .9, 1.])),
         'lambda_l2': float(rng.choice([0, 1, 5, 20, 50])), 'lambda_l1': float(rng.choice([0, 0, .5, 2])),
         'min_split_gain': float(rng.choice([0, 0, .1, .5])), 'learning_rate': float(rng.choice([.03, .05])),
         'max_bin': int(rng.choice([63, 255, 511])), 'path_smooth': float(rng.choice([0, 0, 1, 10])),
         'extra_trees': bool(rng.rand() < .2)}
    nmax = 1500 if P['learning_rate'] < .05 else 1000
    r = evalua(P, nmax); m = max(r, key=lambda x: x[1])
    res.append(dict(cfg=P, n=m[0], h0=m[1], h1=m[2], total=m[3]))
    print('%2d  h0 %.5f  h1 %.5f (dif base %+.5f)  total %.5f  n=%d  %s  %.0fs' % (
        i, m[1], m[2], m[2] - n0[2], m[3], m[0], {k: P[k] for k in ('num_leaves', 'min_child_samples', 'feature_fraction',
        'lambda_l2', 'learning_rate', 'extra_trees', 'path_smooth')}, time.time() - t0), flush=True)
res.sort(key=lambda r: -r['h0'])
json.dump(res, open(E.OUT / 'busca_lgb_completo.json', 'w'), indent=1, default=float)
print('mejores 3 por h0 (h1 = mitad no usada para elegir):')
for r in res[:3]:
    print('  h0 %.5f h1 %.5f (base h1 %.5f) n=%d' % (r['h0'], r['h1'], n0[2], r['n']))
