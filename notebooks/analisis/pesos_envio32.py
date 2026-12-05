"""Pesos de la mezcla de envio32 en agosto honesto (LGB y XGB _fsd2t, cat_todas _fsd2, TabICL de 8 corridas).
Rejilla chica alrededor de 1/2/1/4/6; muestra las 10 mejores por la menor ganancia de las dos mitades (h0/h1 por cliente).
Con 675 combinaciones sobre el mismo agosto, una ganancia < ~0.0002 es ruido de selección.
Correr desde la raíz del proyecto: python analisis/pesos_envio32.py"""
import sys, os, glob, itertools; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
ago = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
R = dict(xgb=ago('xgb_fsd2t_completo'), cat=ago('cat_todas_fsd2_completo'), prof=ago('prof_fsd2t_completo'), l127=ago('l127_fsd2t_completo'),
         tab=rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0)))
mz = lambda w: auc3(sum(w[k] * R[k] for k in R) / sum(w.values()))
base = mz(dict(xgb=1, cat=2, prof=1, l127=4, tab=6))
print('1/2/1/4/6: %.5f (h0 %.5f, h1 %.5f)' % tuple(base))
res = []
for x, c, p, l, t in itertools.product((0, 1, 2), (1, 2, 3), (0, 1, 2), (2, 3, 4, 5, 6), (4, 5, 6, 7, 8)):
    d = mz(dict(xgb=x, cat=c, prof=p, l127=l, tab=t)) - base
    res.append((min(d[1], d[2]), d[0], d[1], d[2], f'{x}/{c}/{p}/{l}/{t}'))
for r in sorted(res, reverse=True)[:10]:
    print('%-12s dif %+.5f (h0 %+.5f, h1 %+.5f)' % (r[4], r[1], r[2], r[3]))
