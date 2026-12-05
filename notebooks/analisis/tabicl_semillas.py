"""TabICL con todo el contexto (GPU) promediando semillas: SEL, SEL + deltas y ambos, en agosto honesto.
Lee experimentos/gpu/tabicl_ago_completo_<cols>_ctx0_s<semilla>.npy (vast/tabicl_gpu.py, 4 miembros por semilla).
Para cada promedio: AUC solo y mezcla con los árboles de envio24 (peso w sobre 8 de árboles; w elegido en h0).
Correr desde la raíz del proyecto: python analisis/tabicl_semillas.py"""
import sys, os, glob, re; sys.path.insert(0, os.getcwd())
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
arb = sum(w * rk(prob(f'oofL_{k}_completo')) for k, w in W.items())
F = {}
for cs in ('sel', 'sel_d1'):
    for f in sorted(glob.glob(str(G / f'tabicl_ago_completo_{cs}_ctx0_s*.npy'))):
        F.setdefault(cs, {})[int(re.search(r'_s(\d+)\.npy$', f).group(1))] = np.load(f)
ref = (F['sel'][7] + F['sel_d1'][7]) / 2
b = auc3((arb + 6 * rk(ref)) / 14)
print('envio26 (s7 de SEL y SEL+deltas, peso 6) %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
for cs, d in F.items():
    print('%-7s semillas %s' % (cs, ' '.join('%d:%.5f' % (s, auc3(p)[0]) for s, p in d.items())))
C = {'sel': np.mean(list(F['sel'].values()), 0), 'sel_d1': np.mean(list(F['sel_d1'].values()), 0)}
C['ambos'] = (C['sel'] + C['sel_d1']) / 2
for n, p in C.items():
    res = {w: auc3((arb + w * rk(p)) / (8 + w)) for w in (4, 5, 6, 7, 8, 10, 12)}
    w0 = max(res, key=lambda w: res[w][1])
    print('%-6s (%d+%d semillas) solo %.5f (h0 %.5f, h1 %.5f) | mezcla peso %d: %.5f, vs envio26 %+.5f (h0 %+.5f, h1 %+.5f) | h1 por peso: %s' % (
        n, len(F['sel']), len(F['sel_d1']), *auc3(p), w0, res[w0][0], *(res[w0] - b),
        ' '.join('%d:%+.5f' % (w, res[w][2] - b[2]) for w in res)))
