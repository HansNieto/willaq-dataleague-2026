"""Confirma con 5 semillas las mejores configuraciones de analisis/busca_lgb_completo.py (julio 'completo', agosto honesto).
Configuración y número de árboles se eligieron en h0; lo que vale es h1. Guarda los OOF y prueba cada una dentro de la
mezcla de envio24, en lugar del LGB de 63 hojas (prof) o del de 127 (l127).
Correr desde la raíz del proyecto: python analisis/lgb_ff04.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
B = dict(objective='binary', bagging_freq=1, verbose=-1, num_threads=16)
CFG = {   # las 4 mejores por h0 de experimentos/busca_lgb_completo.json (max_bin 255: la búsqueda no lo pudo cambiar)
    'reg31x': (dict(num_leaves=31, min_child_samples=800, feature_fraction=.4, bagging_fraction=.7, lambda_l2=50, lambda_l1=2,
                    learning_rate=.05, path_smooth=1, extra_trees=True), 1000),
    'reg15': (dict(num_leaves=15, min_child_samples=20, feature_fraction=.8, bagging_fraction=.6, lambda_l2=50, min_split_gain=.5,
                   learning_rate=.03, path_smooth=1), 1350),
    'reg31': (dict(num_leaves=31, min_child_samples=50, feature_fraction=.4, bagging_fraction=.8, lambda_l2=50, lambda_l1=2,
                   min_split_gain=.5, learning_rate=.03, path_smooth=10), 600),
    'ff04_63': (dict(num_leaves=63, min_child_samples=200, feature_fraction=.4, bagging_fraction=.9, lambda_l2=5, lambda_l1=2,
                     learning_rate=.03), 450),
}
SEM = (42, 7, 2026, 1, 99)
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
ref = auc3(prob('oofL_prof_completo'))
print('prof completo (10 semillas) %.5f (h0 %.5f, h1 %.5f)' % tuple(ref))
tab = rk((2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)
P = {k: rk(prob(f'oofL_{k}_completo')) for k in ('xgb', 'cat_todas', 'prof', 'l127')}
mezcla = lambda Q: (Q['xgb'] + 2 * Q['cat_todas'] + Q['prof'] + 4 * Q['l127'] + 3 * tab) / 11
b = auc3(mezcla(P))
for n, (c, k) in CFG.items():
    t0 = time.time(); f = E.OUT / f'oofL_{n}_completo.parquet'
    if not f.exists():
        p = np.mean([lgb.train({**B, **c, 'seed': s}, lgb.Dataset(tr.loc[a, cols], ya), k).predict(tr.loc[ev, cols]) for s in SEM], 0)
        pd.Series(p, index=ev).rename('p').to_frame().to_parquet(f)
    p = prob(f'oofL_{n}_completo'); r = auc3(p)
    print('%-8s %.5f (h0 %.5f, h1 %.5f) | dif con prof: h1 %+.5f  %.0fs' % (n, *r, r[2] - ref[2], time.time() - t0))
    for q in ('prof', 'l127'):
        m = auc3(mezcla({**P, q: rk(p)}))
        print('   en la mezcla en lugar de %-4s: %+.5f (h0 %+.5f, h1 %+.5f)' % (q, *(m - b)))
