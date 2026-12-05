"""¿Suman nuevo + psale (FS=1) a TabICL? Agosto honesto, contexto completo, semillas 7 y 42 x (SEL, SEL + deltas), a igualdad
de semillas con las corridas sin FS (vast/cola80.sh ago). Mira TabICL solo y la mezcla tipo envio29 (TabICL con peso 6),
donde el TabICL de 4 corridas reemplaza al de 8. Correr desde la raíz, con los .npy de agosto ya en experimentos/gpu/:
python analisis/tabicl_fs_ago.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
G = E.OUT / 'gpu'
uno = lambda cols, s, fs: np.load(G / f'tabicl_ago_completo_{cols}_ctx0{"_fs" if fs else ""}_s{s}.npy')
T = {fs: np.mean([uno(c, s, fs) for c in ('sel', 'sel_d1') for s in (7, 42)], 0) for fs in (False, True)}
for c in ('sel', 'sel_d1'):
    for s in (7, 42):
        print('%-6s s%-3d sin FS %.5f | con FS %.5f (h0 %+.5f, h1 %+.5f)' % (
            c, s, auc3(uno(c, s, False))[0], auc3(uno(c, s, True))[0], *(auc3(uno(c, s, True)) - auc3(uno(c, s, False)))[1:]))
r0, r1 = auc3(T[False]), auc3(T[True])
print('promedio 4 corridas: sin FS %.5f | con FS %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)' % (r0[0], r1[0], *(r1 - r0)))
A = sum(w * rk(prob(f'oofL_{k}_fs_completo')) for k, w in dict(xgb=1, cat_todas=2, prof=1, l127=4).items())
m0, m1 = auc3((A + 6 * rk(T[False])) / 14), auc3((A + 6 * rk(T[True])) / 14)
print('mezcla tipo envio29 (TabICL de 4 corridas): sin FS %.5f | con FS %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)' % (m0[0], m1[0], *(m1 - m0)))
print('spearman TabICL con y sin FS: %.4f' % pd.Series(T[True]).corr(pd.Series(T[False]), method='spearman'))
