"""Mayo no tiene mes anterior en los datos (no hay abril): sus deltas D1 son NaN por falta de datos, no porque el
cliente sea nuevo. ¿Eso confunde al modelo? Agosto honesto (julio limpio) con LGB profundo, 3 semillas.
Correr desde la raíz del proyecto."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr.copy(); idx, y = L.filas_julio('rec'); cols = E.SEL + D1COLS
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
P = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
         bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
tr['SIN_HIST'] = (tr.MI == 0).astype(int)
mi_a = tr.loc[a, 'MI'].values
print('D1 no nulo por mes:', tr.groupby('MI')[D1COLS[0]].apply(lambda s: round(s.notna().mean(), 2)).to_dict(), flush=True)


def corre(nombre, filas, cs, w=None):
    ya = y[filas].astype(int).values
    ms = [lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[filas, cs], ya, weight=w), 400) for s in (42, 7, 2026)]
    print('%-22s' % nombre, '  '.join('%d: %.4f' % (n, roc_auc_score(yv, np.mean(
        [m.predict(tr.loc[ev, cs], num_iteration=n) for m in ms], 0))) for n in (200, 300, 400)), flush=True)


corre('base (may+jun+jul)', a, cols)
corre('sin mayo', a[mi_a > 0], cols)
corre('indicador mayo', a, cols + ['SIN_HIST'])
corre('mayo peso 0.5', a, cols, w=np.where(mi_a == 0, .5, 1.))
