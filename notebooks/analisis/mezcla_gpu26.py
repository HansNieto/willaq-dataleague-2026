"""Como analisis/mezcla_gpu.py, pero sobre la mezcla de envio26 (árboles de envio24 + TabICL de contexto completo, peso 6):
para cada modelo de la GPU (experimentos/gpu/*.npy, agosto honesto) mide cuánto suma encima de envio26.
El peso se elige en h0 y se reporta en h1 (y en total).
Correr desde la raíz del proyecto: python analisis/mezcla_gpu26.py [patrón de archivos, por defecto *ago*]"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
G = E.OUT / 'gpu'
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
arboles = sum(w * rk(prob(f'oofL_{k}_completo')) for k, w in W.items())
full = rk((np.load(G / 'tabicl_ago_completo_sel_ctx0_s7.npy') + np.load(G / 'tabicl_ago_completo_sel_d1_ctx0_s7.npy')) / 2)
m26 = (arboles + 6 * full) / 14
b = auc3(m26); print('envio26 (agosto honesto) %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
pat = sys.argv[1] if len(sys.argv) > 1 else '*ago*'
for f in sorted(glob.glob(str(G / f'{pat}.npy'))):
    p = np.load(f); assert len(p) == len(ev), f
    r = auc3(p); n = os.path.basename(f)[:-4]
    res = {w: auc3((14 * m26 + w * rk(p)) / (14 + w)) for w in (1, 2, 3, 4, 6, 8)}
    w0 = max(res, key=lambda w: res[w][1])
    print('%-42s solo %.5f (h0 %.5f h1 %.5f) | +peso %d/14: %+.5f (h0 %+.5f, h1 %+.5f) | h1 por peso: %s' % (
        n, *r, w0, *(res[w0] - b), ' '.join('%d:%+.5f' % (w, res[w][2] - b[2]) for w in res)))
