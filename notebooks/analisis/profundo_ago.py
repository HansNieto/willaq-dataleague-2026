"""LGB 'profundo' (estilo envio4: 63 hojas, mcs 100, muchos árboles = más memorización) con deltas, en agosto honesto."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS
tr = L.tr; idx, y = L.filas_julio('rec'); cols = E.SEL + D1COLS
a = idx[tr.loc[idx,'MI'].values < 3]; ev = tr.index[tr.MI==3]; yv = tr.TARGET[ev].astype(int).values
P = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8,
         bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
ps = {n: [] for n in (200, 400, 700, 1000)}
for s in (42, 7, 2026):
    m = lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, cols], y[a].astype(int)), 1000)
    for n in ps: ps[n].append(m.predict(tr.loc[ev, cols], num_iteration=n))
for n, v in ps.items():
    p = np.mean(v, 0); print('profundo %4d árboles: %.4f' % (n, roc_auc_score(yv, p)), flush=True)
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_lgbprof{n}_d1_rec.parquet')
