"""Suma a la mezcla de envio24 los modelos corridos en vast.ai (agosto honesto) y mide cuánto aportan.
Los .npy de la GPU (vast/tabicl_gpu.py, vast/nn_gpu.py) se bajan a experimentos/gpu/ y vienen en el orden de las filas
de agosto de exp_limpio.DF, el mismo que tr.index[tr.MI == 3].
Para cada modelo nuevo: AUC solo, y mezcla envio24 + peso w (sobre 11) elegido en h0 y reportado en h1.
Correr desde la raíz del proyecto: python analisis/mezcla_gpu.py [patrón de archivos, por defecto *ago*]"""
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
tab = rk((2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
arboles = sum(w * rk(prob(f'oofL_{k}_completo')) for k, w in W.items())
m24 = (arboles + 3 * tab) / 11
b = auc3(m24); print('envio24 (agosto honesto) %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
pat = sys.argv[1] if len(sys.argv) > 1 else '*ago*'
for f in sorted(glob.glob(str(E.OUT / 'gpu' / f'{pat}.npy'))):
    p = np.load(f); assert len(p) == len(ev), f
    r = auc3(p); n = os.path.basename(f)[:-4]
    res = {w: auc3((11 * m24 + w * rk(p)) / (11 + w)) for w in (1, 2, 3, 4, 6)}
    w0 = max(res, key=lambda w: res[w][1])
    sus = auc3((arboles + 3 * rk(p)) / 11)   # en lugar del TabICL de envio24
    print('%-42s solo %.5f (h0 %.5f h1 %.5f) | +peso %d: %+.5f (h0 %+.5f, h1 %+.5f) | en lugar del TabICL: %+.5f (h1 %+.5f)' % (
        n, *r, w0, *(res[w0] - b), *(sus - b)[[0, 2]]))
