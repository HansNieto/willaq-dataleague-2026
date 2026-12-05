"""Receta para envio18 en agosto honesto: envio17 + LGB 511 hojas + TabICL con deltas (5000/mes x3).
Correr desde la raíz del proyecto."""
import sys, os, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))

t10 = prob('oofL_tabicl_ctx10000_s42_rec')
tab = (2 * t10 + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
tabd1 = sum(prob(f'oofL_tabicl_d1_ctx5000_s{s}_rec') for s in (42, 7, 2026)) / 3
print('TabICL actual solo %.4f | TabICL con deltas 5000x3 solo %.4f | promedio de ambos %.4f | spearman %.3f' % (
    roc_auc_score(yv, tab), roc_auc_score(yv, tabd1), roc_auc_score(yv, (tab + tabd1) / 2),
    pd.Series(np.asarray(tab)).corr(pd.Series(np.asarray(tabd1)), method='spearman')))
C = dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
         l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), l511=rk(prob('oofL_memo_l511_m40_250_d1_rec')),
         tab=rk(tab), tabd1=rk(tabd1))
mez = lambda w: sum(v * C[k] for k, v in w.items() if v) / sum(w.values())
W17 = dict(xgb=1, cat=2, prof=1, l127=4, tab=3)
ref = auc3(mez(W17)); print('\nenvio17 %.4f (h0 %.4f h1 %.4f)' % ref)
REC = {'TabICL con deltas en vez del actual': dict(xgb=1, cat=2, prof=1, l127=4, tabd1=3),
       'ambos TabICL (1.5 + 1.5)': dict(xgb=1, cat=2, prof=1, l127=4, tab=1.5, tabd1=1.5),
       'ambos TabICL (2 + 2)': dict(xgb=1, cat=2, prof=1, l127=4, tab=2, tabd1=2),
       '+ l511 2': dict(xgb=1, cat=2, prof=1, l127=4, l511=2, tab=3),
       'l127 2 + l511 2': dict(xgb=1, cat=2, prof=1, l127=2, l511=2, tab=3),
       'l127 2 + l511 2 + ambos TabICL 2+2': dict(xgb=1, cat=2, prof=1, l127=2, l511=2, tab=2, tabd1=2),
       'l127 3 + l511 2 + ambos TabICL 2+2': dict(xgb=1, cat=2, prof=1, l127=3, l511=2, tab=2, tabd1=2)}
for n, w in REC.items():
    r = auc3(mez(w)); print('%-38s %.4f  %+.4f (h0 %+.4f h1 %+.4f)' % (n, r[0], r[0] - ref[0], r[1] - ref[1], r[2] - ref[2]))

# rejilla chica alrededor de la mejor idea
K = ['xgb', 'cat', 'prof', 'l127', 'l511', 'tab', 'tabd1']; res = []
for w in itertools.product((0, 1, 2), (1, 2, 3), (0, 1, 2), (2, 3, 4), (0, 1, 2), (1, 2, 3), (0, 1, 2, 3)):
    res.append((*w, roc_auc_score(yv, mez(dict(zip(K, w))))))
D = pd.DataFrame(res, columns=K + ['auc']).sort_values('auc', ascending=False)
H = [auc3(mez(dict(zip(K, f[K].values)))) for _, f in D.head(10).iterrows()]
D10 = D.head(10).copy(); D10['h0'] = [h[1] for h in H]; D10['h1'] = [h[2] for h in H]
print('\nrejilla (mejores 10):'); print(D10.round(4).to_string(index=False))
