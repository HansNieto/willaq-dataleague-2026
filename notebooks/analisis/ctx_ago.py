"""¿Cuánto vale pasar TabICL de 200 mil a 270 mil filas de contexto en septiembre (envio31 contra envio32)? Análogo en agosto
honesto (vie 4 dic, mediodía): 150 mil filas (50000 por mes x 3) contra las 202 mil completas (misma razón, ~0.74), con las
mismas semillas (7, 42) y juegos de variables (sel, sel_d1). Mezcla de envio32 con cada TabICL de 4 corridas en el lugar de t8.
Correr desde la raíz del proyecto: python analisis/ctx_ago.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
ago = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
G = E.OUT / 'gpu'
R = dict(xgb=ago('xgb_fsd2t_completo'), cat=ago('cat_todas_fsd2_completo'), prof=ago('prof_fsd2t_completo'), l127=ago('l127_fsd2t_completo'))
W = dict(xgb=1, cat=2, prof=1, l127=4, tab=6)
mz = lambda t: auc3((sum(W[k] * R[k] for k in R) + W['tab'] * rk(t)) / sum(W.values()))
T = {}
for ctx in ('0', '50000'):
    F = [G / f'tabicl_ago_completo_{c}_ctx{ctx}_s{s}.npy' for c in ('sel', 'sel_d1') for s in (7, 42)]
    T[ctx] = np.mean([np.load(f) for f in F], 0)
    print('contexto %-6s (4 corridas): sola %.5f | mezcla %.5f (h0 %.5f, h1 %.5f)' % (ctx, auc3(T[ctx])[0], *mz(T[ctx])))
d = mz(T['0']) - mz(T['50000'])
print('202 mil - 150 mil en la mezcla: %+.5f (h0 %+.5f, h1 %+.5f)' % tuple(d))
