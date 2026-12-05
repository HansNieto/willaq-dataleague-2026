"""LGB profundo (63 hojas, 300 árboles) y LGB 127 hojas (400) con 10 semillas en agosto honesto; guarda los OOF
y mide cuánto suma a la mezcla de envio16. Correr desde la raíz del proyecto."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, y = L.filas_julio('rec'); cols = E.SEL + D1COLS
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
ya = y[a].astype(int).values; Xa, Xe = tr.loc[a, cols], tr.loc[ev, cols]
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
S10 = (42, 7, 2026, 1, 99, 123, 5, 11, 13, 17)
base = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5,
            verbose=-1, num_threads=16)
for nombre, P, n in [('prof300', dict(num_leaves=63, min_child_samples=100), 300),
                     ('lgb127_400', dict(num_leaves=127, min_child_samples=60), 400)]:
    p = np.mean([lgb.train({**base, **P, 'seed': s}, lgb.Dataset(Xa, ya), n).predict(Xe) for s in S10], 0)
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_{nombre}_s10_d1_rec.parquet')
    print('%-12s 10 semillas: %.4f' % (nombre, roc_auc_score(yv, p)), flush=True)

prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))
t10 = prob('oofL_tabicl_ctx10000_s42_rec')
tab = rk((2 * t10 + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)
xg, ca = rk(prob('oofL_xgb_d1x3_rec')), rk(prob('oofL_cat_d1_rec'))
v16 = (xg + 2 * ca + rk((prob('oofL_lgbprof200_d1_rec') + prob('oofL_lgbprof400_d1_rec')) / 2)
       + 4 * rk(prob('oofL_lgb127_400_d1_rec')) + 3 * tab) / 11
v17 = (xg + 2 * ca + rk(prob('oofL_prof300_s10_d1_rec')) + 4 * rk(prob('oofL_lgb127_400_s10_d1_rec')) + 3 * tab) / 11
a16, a17 = auc3(v16), auc3(v17)
print('envio16 %.4f (h0 %.4f h1 %.4f)\nenvio17 %.4f (h0 %.4f h1 %.4f)  -> %+.4f' % (a16 + a17 + (a17[0] - a16[0],)))
