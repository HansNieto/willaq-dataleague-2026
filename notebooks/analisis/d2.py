"""Deltas a 2 meses (D2 = valor en t − valor en t−2 del mismo cliente) en agosto honesto con LGB profundo.
Mayo y junio no tienen t−2 (NaN); julio y agosto sí. Correr desde la raíz del proyecto."""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS, LAG_VARS


def agregar_d2(df, vs):
    d = df.copy()
    unica = ~d.duplicated(['HUELLA', 'MI'], keep=False)
    prev = d.loc[unica, ['HUELLA', 'MI'] + vs].copy(); prev['MI'] += 2
    prev = prev.rename(columns={c: f'L2_{c}' for c in vs})
    m = d[['HUELLA', 'MI']].reset_index().merge(prev, on=['HUELLA', 'MI'], how='left').set_index('index').loc[d.index]
    for c in vs:
        d[f'D2_{c}'] = (d[c] - m[f'L2_{c}']).where(unica)
    return d


DF = agregar_d2(L.DF, LAG_VARS); D2COLS = [f'D2_{c}' for c in LAG_VARS]
tr = DF[DF.SET == 'train']; idx, y = L.filas_julio('rec')
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
ya = y[a].astype(int).values
print('D2 no nulo: entrenamiento %.2f, agosto %.2f, sep %.2f' % (
    tr.loc[a, D2COLS[0]].notna().mean(), tr.loc[ev, D2COLS[0]].notna().mean(),
    DF.loc[DF.SET == 'test', D2COLS[0]].notna().mean()), flush=True)
P = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
         bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
for nombre, cols in [('D1', E.SEL + D1COLS), ('D1+D2', E.SEL + D1COLS + D2COLS)]:
    t = time.time()
    ms = [lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, cols], ya), 400) for s in (42, 7, 2026)]
    print('%-6s' % nombre, '  '.join('%d: %.4f' % (n, roc_auc_score(yv, np.mean([m.predict(tr.loc[ev, cols], num_iteration=n)
                                                                              for m in ms], 0))) for n in (200, 300, 400)),
          ' %ds' % (time.time() - t), flush=True)
