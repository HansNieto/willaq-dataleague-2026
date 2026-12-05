import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS
tr = L.tr; idx, y = L.filas_julio('rec')
a = idx[tr.loc[idx,'MI'].values < 3]; ev = tr.index[tr.MI==3]; yv = tr.TARGET[ev].astype(int).values
PX = {**E.p_xgb_optuna(), 'objective':'binary:logistic','tree_method':'hist','max_cat_to_onehot':1,'nthread':16,'verbosity':0}
PL = {'objective':'binary','verbose':-1,'num_threads':16, **E.p_lgb_optuna()}
sin = [c for c in D1COLS if c != 'D1_MESES_VIG_CREORI_MIN']
for nm, cols in (('base', E.SEL), ('D1 todas', E.SEL + D1COLS), ('D1 sin reloj', E.SEL + sin)):
    px = [xgb.train({**PX,'seed':s}, xgb.DMatrix(tr.loc[a,cols], y[a].astype(int), enable_categorical=True), 380).predict(xgb.DMatrix(tr.loc[ev,cols], enable_categorical=True)) for s in (42,7,2026,11)]
    pl = [lgb.train({**PL,'seed':s}, lgb.Dataset(tr.loc[a,cols], y[a].astype(int)), 280).predict(tr.loc[ev,cols]) for s in (42,7,2026,11)]
    print('%-13s XGB %.4f (%s) | LGB %.4f (%s)' % (nm, roc_auc_score(yv, np.mean(px,0)), ' '.join('%.4f' % roc_auc_score(yv,p) for p in px),
          roc_auc_score(yv, np.mean(pl,0)), ' '.join('%.4f' % roc_auc_score(yv,p) for p in pl)), flush=True)
