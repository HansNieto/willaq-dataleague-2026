"""Evalúa en agosto honesto las corridas de la segunda GPU (vie 4 dic): TabDPT y variantes de TabICL (sel_d2, N_EST=8).
Uso: python analisis/eval_fm2.py "etiqueta=patron_glob" ...   (patrones relativos a experimentos/gpu/, p. ej.
     "dpt=tabdpt_ago_completo_sel_d1_ctx2048_s*.npy"  "d2=tabicl_ago_completo_sel_d2_ctx0_s*.npy")
Para cada etiqueta: AUC sola (h0/h1 por cliente), spearman con el TabICL de 8 corridas (t8) y con l127, y en la mezcla de
envio32 (xgb 1, cat 2, prof 1, l127 4, tab 6, árboles a semillas de producción):
  extra w   = la nueva con peso w además de t8
  mitad     = el lugar de TabICL (peso 6) repartido 3 t8 + 3 nueva
  reemplazo = la nueva en lugar de t8
  +runs     = t8 promediado (probabilidades) junto con las corridas nuevas, como si fueran más miembros del TabICL
Correr desde la raíz del proyecto."""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
sp = lambda a, b: pd.Series(np.asarray(a)).corr(pd.Series(np.asarray(b)), method='spearman')
ago = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
G = E.OUT / 'gpu'
F8 = [f for f in glob.glob(str(G / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8, F8
P8 = [np.load(f) for f in F8]
R = dict(xgb=ago('xgb_fsd2t_completo'), cat=ago('cat_todas_fsd2_completo'), prof=ago('prof_fsd2t_completo'), l127=ago('l127_fsd2t_completo'),
         tab=rk(np.mean(P8, 0)))
W = dict(xgb=1, cat=2, prof=1, l127=4, tab=6)
mz = lambda R2, W2: auc3(sum(W2[k] * R2[k] for k in W2) / sum(W2.values()))
base = mz(R, W)
print('t8 solo %.5f | mezcla envio32 %.5f (h0 %.5f, h1 %.5f)' % (auc3(np.mean(P8, 0))[0], *base), flush=True)
for arg in sys.argv[1:]:
    et, pat = arg.split('=', 1)
    F = sorted(glob.glob(str(G / pat)))
    if not F:
        print('%s: sin archivos (%s)' % (et, pat)); continue
    P = [np.load(f) for f in F]
    assert all(len(p) == len(ev) for p in P), [len(p) for p in P]
    p = np.mean(P, 0); r = rk(p)
    a = auc3(p)
    print('\n== %s: %d corridas %s' % (et, len(F), [os.path.basename(f) for f in F]))
    for f, q in zip(F, P):
        print('   %-55s %.5f' % (os.path.basename(f), roc_auc_score(yv, q)))
    print('   sola %.5f (h0 %.5f, h1 %.5f) | spearman con t8 %.4f, con l127 %.4f' % (*a, sp(p, R['tab']), sp(p, R['l127'])))
    for w in (2, 4, 6):
        d = mz({**R, 'new': r}, {**W, 'new': w}) - base
        print('   extra %d    %+.5f (h0 %+.5f, h1 %+.5f)' % (w, *d))
    d = mz({**R, 'new': r}, {**W, 'tab': 3, 'new': 3}) - base
    print('   mitad      %+.5f (h0 %+.5f, h1 %+.5f)' % tuple(d))
    d = mz({**R, 'tab': r}, W) - base
    print('   reemplazo  %+.5f (h0 %+.5f, h1 %+.5f)' % tuple(d))
    d = mz({**R, 'tab': rk(np.mean(P8 + P, 0))}, W) - base
    print('   +runs      %+.5f (h0 %+.5f, h1 %+.5f)  [t8 + %d corridas]' % (*d, len(P)), flush=True)
