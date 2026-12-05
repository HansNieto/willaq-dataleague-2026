"""Componentes nuevos para la mezcla tipo envio29, en agosto honesto (vie 4 dic, madrugada). Todos con las variables de
envio29 (SEL + deltas + nuevo + psale) y 5 semillas; se suman a la mezcla con peso 1 y 2 (sobre 14).
  D1 LGB extra_trees (umbrales al azar)      D2 LGB linear_tree (hojas con regresión lineal)
  D3 LGB subespacio (feature_fraction 0.3)   D4 LGB GOSS
  D5 XGB profundo (max_depth 8, colsample 0.5)
Correr desde la raíz del proyecto: python analisis/diversidad.py [D1 D2 ...]"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS

QUE = sys.argv[1:] or ['D1', 'D2', 'D3', 'D4', 'D5']
tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
t0 = time.time()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
c2 = cols + salida.NUEVAS
print('variables listas  %.0fs' % (time.time() - t0), flush=True)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
C = {k: rk(prob(f'oofL_{k}_fs_completo')) for k in ('xgb', 'cat_todas', 'prof', 'l127')}
M = C['xgb'] + 2 * C['cat_todas'] + C['prof'] + 4 * C['l127'] + 6 * t8
b = auc3(M / 14)
print('envio29 (agosto) %.5f (h0 %.5f, h1 %.5f)' % tuple(b), flush=True)
SEM = (42, 7, 2026, 1, 99)
LP = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8,
          bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)


def lg(extra, n):
    return np.mean([lgb.train({**LP, **extra, 'seed': s}, lgb.Dataset(tr.loc[a, c2], ya), n).predict(tr.loc[ev, c2]) for s in SEM], 0)


def xg():
    P = dict(objective='binary:logistic', tree_method='hist', max_depth=8, eta=.03, subsample=.8, colsample_bytree=.5,
             min_child_weight=20, reg_lambda=5, max_cat_to_onehot=1, nthread=16, verbosity=0)
    dx = xgb.DMatrix(tr.loc[a, c2], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev, c2], enable_categorical=True)
    return np.mean([xgb.train({**P, 'seed': s}, dx, 500).predict(de) for s in SEM], 0)


F = {'D1': ('LGB extra_trees', lambda: lg({'extra_trees': True}, 600)),
     'D2': ('LGB linear_tree', lambda: lg({'linear_tree': True, 'num_leaves': 31, 'linear_lambda': 10}, 300)),
     'D3': ('LGB subespacio 0.3', lambda: lg({'feature_fraction': .3}, 350)),
     'D4': ('LGB GOSS', lambda: lg({'data_sample_strategy': 'goss', 'bagging_fraction': 1., 'bagging_freq': 0}, 300)),
     'D5': ('XGB profundo', xg)}
for k in QUE:
    n, fn = F[k]; p = fn(); r = auc3(p); q = rk(p)
    sp = pd.Series(q).corr(pd.Series(M), method='spearman')
    m1, m2 = auc3((M + q) / 15), auc3((M + 2 * q) / 16)
    print('%s %-20s solo %.5f (h0 %.5f, h1 %.5f) spearman %.4f | +peso1 %+.5f (h0 %+.5f, h1 %+.5f) | +peso2 %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        k, n, *r, sp, *(m1 - b), *(m2 - b), time.time() - t0), flush=True)
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_div_{k}_fs_completo.parquet')
