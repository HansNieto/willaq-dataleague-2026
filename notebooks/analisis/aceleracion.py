"""Aceleración de los cambios (vie 4 dic ~4 pm): D1P_<var> = cambio del mes anterior (t−1 menos t−2) = D2 − D1, y ACC_<var> = D1 − D1P,
para las 16 variables de LAG_VARS; los árboles no pueden restar variables. Agosto honesto, LGB prof y l127 (3 semillas, variables
de envio32), solos y en la mezcla tipo envio32. Correr desde la raíz del proyecto: python analisis/aceleracion.py"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2

t0 = time.time()
tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
c4 = cols + salida.NUEVAS + D2COLS + EXTRA

y1 = Y[a].astype(int).values
print('variables listas %.0fs' % (time.time() - t0), flush=True)
from historia import LAG_VARS
D1P = [f'D1P_{v}' for v in LAG_VARS]; ACC = [f'ACC_{v}' for v in LAG_VARS]
for v in LAG_VARS:
    tr[f'D1P_{v}'] = tr[f'D2_{v}'] - tr[f'D1_{v}']; tr[f'ACC_{v}'] = tr[f'D1_{v}'] - tr[f'D1P_{v}']
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
CF = dict(prof=(63, 100, 300), l127=(127, 60, 400))
fit = lambda k, c: np.mean([lgb.train({**LP, 'num_leaves': CF[k][0], 'min_child_samples': CF[k][1], 'seed': s},
                                      lgb.Dataset(tr.loc[a, c], y1), CF[k][2]).predict(tr.loc[ev, c]) for s in (42, 7, 2026)], 0)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
X, C = rk(prob('oofL_xgb_fsd2t_completo')), rk(prob('oofL_cat_todas_fsd2_completo'))
mz = lambda pr, l1: auc3((X + 2 * C + rk(pr) + 4 * rk(l1) + 6 * t8) / 14)
V = {'base': c4, '+D1P': c4 + D1P, '+D1P +ACC': c4 + D1P + ACC}
for v, c in V.items():
    P = {k: fit(k, c) for k in CF}
    r = [auc3(P[k]) for k in CF]; m = mz(P['prof'], P['l127'])
    if v == 'base':
        B, b = r, m
        print('base: prof %.5f, l127 %.5f, mezcla %.5f (h0 %.5f, h1 %.5f)  %.0fs' % (r[0][0], r[1][0], *m, time.time() - t0), flush=True)
    else:
        print('%-10s prof %+.5f (h0 %+.5f, h1 %+.5f) | l127 %+.5f (h0 %+.5f, h1 %+.5f) | mezcla %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
            v, *(r[0] - B[0]), *(r[1] - B[1]), *(m - b), time.time() - t0), flush=True)
