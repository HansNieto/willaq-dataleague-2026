import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
tr = L.tr
g = (pd.util.hash_pandas_object(tr.HUELLA, index=False).values % 2).astype(int)
gs = pd.Series(g, index=tr.index)
PX = {**E.p_xgb_optuna(), 'objective':'binary:logistic','tree_method':'hist','max_cat_to_onehot':1,'nthread':16,'verbosity':0}
ev_all = tr.index[tr.MI==3]
for v in ('dado','rec','sin_julio'):
    idx, y = L.filas_julio(v)
    out = []
    for nr in (300, 450):
        a_auc = []
        for s in (0,1):
            a = idx[(tr.loc[idx,'MI'].values < 3) & (gs[idx].values == s)]
            ev = ev_all[gs[ev_all].values != s]
            m = xgb.train(PX, xgb.DMatrix(tr.loc[a, E.SEL], y[a].astype(int), enable_categorical=True), nr)
            a_auc.append(roc_auc_score(tr.TARGET[ev], m.predict(xgb.DMatrix(tr.loc[ev, E.SEL], enable_categorical=True))))
        out.append('%d árboles: %.4f' % (nr, np.mean(a_auc)))
    print('%-10s' % v, ' | '.join(out), flush=True)
