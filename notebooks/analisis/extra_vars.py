"""Variables que el diagnóstico de residuos (analisis/residuos.py) marca y que el modelo no usa:
NRO_DESEMBOLSOS_ENT_ULT60M (los que desembolsan seguido salen subestimados), STD6_12, SALDO_COEF_VAR_ENT_ULT24M; GENERO solo
como referencia. LGB profundo (63 hojas) y LGB 127 hojas en agosto honesto, mismas semillas con y sin las variables, solos y
reemplazándolos en la mezcla de envio17. Correr desde la raíz del proyecto."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, y = L.filas_julio('rec')
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))
SEM = (42, 7, 2026)
BASE = E.SEL + D1COLS
VAR = {'base (SEL + D1)': BASE,
       '+ NRO_DESEMBOLSOS': BASE + ['NRO_DESEMBOLSOS_ENT_ULT60M'],
       '+ 3 marcadas': BASE + ['NRO_DESEMBOLSOS_ENT_ULT60M', 'STD6_12', 'SALDO_COEF_VAR_ENT_ULT24M'],
       '+ 3 marcadas + GENERO (referencia)': BASE + ['NRO_DESEMBOLSOS_ENT_ULT60M', 'STD6_12', 'SALDO_COEF_VAR_ENT_ULT24M', 'GENERO']}
P = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5,
         verbose=-1, num_threads=16)
MOD = {'prof': (dict(num_leaves=63, min_child_samples=100), 300), 'l127': (dict(num_leaves=127, min_child_samples=60), 400)}

tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
resto = 1 * rk(prob('oofL_xgb_d1x3_rec')) + 2 * rk(prob('oofL_cat_d1_rec')) + 3 * rk(tab)   # envio17 sin los dos LGB
out = {}
for vn, cols in VAR.items():
    for mn, (pm, n) in MOD.items():
        out[(vn, mn)] = np.mean([lgb.train({**P, **pm, 'seed': s}, lgb.Dataset(tr.loc[a, cols], y[a].astype(int)), n)
                                 .predict(tr.loc[ev, cols]) for s in SEM], axis=0)
    r = auc3((resto + rk(out[(vn, 'prof')]) + 4 * rk(out[(vn, 'l127')])) / 11)
    if vn.startswith('base'): ref = r
    print('%-36s LGB prof %.4f | LGB 127 %.4f | mezcla envio17 %.5f  %+.5f (h0 %+.5f h1 %+.5f)' % (
        vn, roc_auc_score(yv, out[(vn, 'prof')]), roc_auc_score(yv, out[(vn, 'l127')]), r[0], r[0] - ref[0], r[1] - ref[1], r[2] - ref[2]), flush=True)
