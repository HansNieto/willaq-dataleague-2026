import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS
tr = L.tr; idx, y = L.filas_julio('rec'); cols = E.SEL + D1COLS
a = idx[tr.loc[idx,'MI'].values < 3]; ev = tr.index[tr.MI==3]; yv = tr.TARGET[ev].astype(int).values
PX = {**E.p_xgb_optuna(), 'objective':'binary:logistic','tree_method':'hist','max_cat_to_onehot':1,'nthread':16,'verbosity':0}
PL = {'objective':'binary','verbose':-1,'num_threads':16, **E.p_lgb_optuna()}
dx = xgb.DMatrix(tr.loc[a,cols], y[a].astype(int), enable_categorical=True); de = xgb.DMatrix(tr.loc[ev,cols], enable_categorical=True)
px = np.mean([xgb.train({**PX,'seed':s}, dx, 340).predict(de) for s in (42,7,2026)], 0)
pl = np.mean([lgb.train({**PL,'seed':s}, lgb.Dataset(tr.loc[a,cols], y[a].astype(int)), 275).predict(tr.loc[ev,cols]) for s in (42,7,2026)], 0)
print('xgb_d1 3 semillas %.4f | lgb_d1 3 semillas %.4f' % (roc_auc_score(yv, px), roc_auc_score(yv, pl)))
pd.Series(px, index=ev).rename('p').to_frame().to_parquet(E.OUT/'oofL_xgb_d1x3_rec.parquet')
pd.Series(pl, index=ev).rename('p').to_frame().to_parquet(E.OUT/'oofL_lgb_d1x3_rec.parquet')
