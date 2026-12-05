"""Modelos diversos con deltas en agosto honesto (julio limpio): RF, ExtraTrees, LGB DART, XGB profundo, LGB 127 hojas."""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import exp_limpio as L, experimentos as E
from historia import D1COLS
tr = L.tr; idx, y = L.filas_julio('rec'); cols = E.SEL + D1COLS
a = idx[tr.loc[idx,'MI'].values < 3]; ev = tr.index[tr.MI==3]; yv = tr.TARGET[ev].astype(int).values
ya = y[a].astype(int).values
def guarda(n, p):
    print('%-14s %.4f' % (n, roc_auc_score(yv, p)), flush=True)
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT/f'oofL_{n}_d1_rec.parquet')
# matrices numéricas para sklearn (categóricas -> códigos, NaN -> -999)
def num(dd):
    z = dd[cols].copy()
    for c in z.columns:
        if c in E.CAT: z[c] = z[c].cat.codes
    return z.astype('float32').fillna(-999).values
Xa, Xe = num(tr.loc[a]), num(tr.loc[ev])
t = time.time()
guarda('rf', RandomForestClassifier(500, min_samples_leaf=80, max_features=.3, n_jobs=16, random_state=0).fit(Xa, ya).predict_proba(Xe)[:, 1]); print(' %ds' % (time.time()-t))
t = time.time()
guarda('et', ExtraTreesClassifier(500, min_samples_leaf=60, max_features=.5, n_jobs=16, random_state=0).fit(Xa, ya).predict_proba(Xe)[:, 1]); print(' %ds' % (time.time()-t))
t = time.time()
PD = dict(objective='binary', boosting='dart', learning_rate=.1, num_leaves=63, min_child_samples=100, feature_fraction=.7,
          bagging_fraction=.8, bagging_freq=1, lambda_l2=5, drop_rate=.1, skip_drop=.5, verbose=-1, num_threads=16)
guarda('lgbdart', np.mean([lgb.train({**PD,'seed':s}, lgb.Dataset(tr.loc[a,cols], ya), 300).predict(tr.loc[ev,cols]) for s in (42,7)], 0)); print(' %ds' % (time.time()-t))
t = time.time()
PXD = dict(objective='binary:logistic', tree_method='hist', max_cat_to_onehot=1, nthread=16, verbosity=0, eta=.05, max_depth=8,
           min_child_weight=20, subsample=.8, colsample_bytree=.7, reg_lambda=5)
dx = xgb.DMatrix(tr.loc[a,cols], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev,cols], enable_categorical=True)
ms = [xgb.train({**PXD,'seed':s}, dx, 500) for s in (42,7,2026)]
for n in (200, 300, 500):
    guarda(f'xgbprof{n}', np.mean([m.predict(de, iteration_range=(0, n)) for m in ms], 0))
print(' %ds' % (time.time()-t))
t = time.time()
P127 = dict(objective='binary', learning_rate=.05, num_leaves=127, min_child_samples=60, feature_fraction=.7, bagging_fraction=.8,
            bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
ms = [lgb.train({**P127,'seed':s}, lgb.Dataset(tr.loc[a,cols], ya), 400) for s in (42,7,2026)]
for n in (150, 250, 400):
    guarda(f'lgb127_{n}', np.mean([m.predict(tr.loc[ev,cols], num_iteration=n) for m in ms], 0))
print(' %ds' % (time.time()-t))
