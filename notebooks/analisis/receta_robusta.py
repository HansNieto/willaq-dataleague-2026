"""Recetas candidatas por mes Y por mitad de clientes (junio, julio reconstruido, agosto), contra envio17.
Necesita analisis/multimes.py. Correr desde la raíz del proyecto."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
K = ['xgb', 'cat', 'prof', 'l127', 'l511', 'tab']; F = {}
for fold in ('jun', 'jul_rec'):
    q = {k: pd.read_parquet(E.OUT / f'oofM_{k}_{fold}.parquet').p for k in K}
    ev = q['xgb'].index
    F[fold] = ((tr.YL if fold == 'jul_rec' else tr.TARGET)[ev].astype(int).values,
               pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2, {k: rk(q[k][ev]) for k in K})
ev = tr.index[tr.MI == 3]; prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
F['ago'] = (tr.TARGET[ev].astype(int).values, pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2,
            dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
                 l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), l511=rk(prob('oofL_memo_l511_m40_250_d1_rec')), tab=rk(tab)))


def tabla(w):
    r = {}
    for f, (yv, h, C) in F.items():
        s = sum(v * C[k] for k, v in w.items() if v) / sum(w.values())
        r[f] = (roc_auc_score(yv, s), roc_auc_score(yv[h == 0], s[h == 0]), roc_auc_score(yv[h == 1], s[h == 1]))
    return r


REC = {'envio17': dict(xgb=1, cat=2, prof=1, l127=4, tab=3),
       'A: xgb1 cat2 prof2 l127 1 l511 2 tab4': dict(xgb=1, cat=2, prof=2, l127=1, l511=2, tab=4),
       'B: xgb2 cat2 prof1 l127 2 l511 2 tab4': dict(xgb=2, cat=2, prof=1, l127=2, l511=2, tab=4),
       'C: xgb1 cat1 prof2 l511 2 tab3': dict(xgb=1, cat=1, prof=2, l511=2, tab=3),
       'D: xgb1 cat2 prof3 l127 1 l511 2 tab4': dict(xgb=1, cat=2, prof=3, l127=1, l511=2, tab=4),
       'E (mejor promedio): xgb2 cat2 l511 1 tab2': dict(xgb=2, cat=2, l511=1, tab=2)}
ref = tabla(REC['envio17'])
for n, w in REC.items():
    r = tabla(w)
    print('%-42s ' % n + '  '.join('%s %+.5f (h0 %+.5f h1 %+.5f)' % (f, r[f][0] - ref[f][0], r[f][1] - ref[f][1], r[f][2] - ref[f][2])
                                    for f in F) + ('' if n != 'envio17' else '   <- referencia: ' + ' '.join('%s %.4f' % (f, ref[f][0]) for f in F)))
