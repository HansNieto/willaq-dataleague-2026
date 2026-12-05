"""Los árboles de producción con menos variables (vie 4 dic, ~4:20 pm; sigue a analisis/podar_ago.py). Agosto honesto,
todo con la regla del ingreso. Mismas recetas que analisis/fe_todas_ago.py (las 95 de producción, en el mismo orden):
LightGBM 63 hojas 300 árboles y 127 hojas 400 árboles con 10 semillas, XGBoost Optuna 340 rondas con 3 semillas.
Las variables que se quitan son las menos útiles según la importancia por permutación en la mitad h0
(experimentos/podar_importancia.csv): la mitad h1 no se usó para elegir.
Uso desde la raíz, sin CLAVE:  K=50,40 python analisis/reducido_ago.py   (K = cuántas variables quedan)"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2
from clave import clave_cliente, marca_ingreso
from features import huella

assert os.environ.get('CLAVE') != 'k2'
t0 = time.time()
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * a1 + 1 * a2
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
c95 = cols + salida.NUEVAS + D2COLS + EXTRA
imp = pd.read_csv(E.OUT / 'podar_importancia.csv', index_col=0)
assert set(imp.index) == set(c95) and len(c95) == 95
orden = list(imp.h0.sort_values().index)   # de menos a más útil en h0
S10 = (42, 7, 2026, 1, 99, 123, 5, 11, 13, 17)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)


def lgb_(c, hojas, mcs, n):
    P = {**LP, 'num_leaves': hojas, 'min_child_samples': mcs}
    return np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), n).predict(tr.loc[ev, c]) for s in S10], 0)


def xgb_(c):
    PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    dx = xgb.DMatrix(tr.loc[a, c], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev, c], enable_categorical=True)
    return np.mean([xgb.train({**PX, 'seed': s}, dx, 340).predict(de) for s in (42, 7, 2026)], 0)


FN = dict(xgb=xgb_, prof=lambda c: lgb_(c, 63, 100, 300), l127=lambda c: lgb_(c, 127, 60, 400))
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
B = {k: rk(prob(f'oofL_{k}_fsd2t_completo')) for k in FN}
CAT = rk(prob('oofL_cat_todas_fsd2_completo'))
fila = lambda nom, s, ref: print('  %-46s %.5f (h0 %.5f, h1 %.5f)  dif %+.5f (h0 %+.5f, h1 %+.5f)' % (nom, *s, *(s - ref)), flush=True)
r95 = {k: auc3(regla(B[k])) for k in B}
r95['3 árboles por igual'] = auc3(regla(B['xgb'] + B['prof'] + B['l127']))
r95['4 árboles por igual (con CatBoost de 95)'] = auc3(regla(B['xgb'] + B['prof'] + B['l127'] + CAT))
print('95 variables (producción):  (%.0fs)' % (time.time() - t0))
for k, s in r95.items():
    fila(k, s, s)
for K in (int(k) for k in os.environ.get('K', '50').split(',')):
    c = [v for v in c95 if v not in set(orden[:95 - K])]
    R = {}
    for k, fn in FN.items():
        f = E.OUT / f'oofL_{k}_red{K}_completo.parquet'
        if not f.exists():
            pd.Series(fn(c), index=ev).rename('p').to_frame().to_parquet(f)
        R[k] = rk(prob(f'oofL_{k}_red{K}_completo'))
    print('\n%d variables  (%.0fs):' % (K, time.time() - t0))
    for k in FN:
        fila(k, auc3(regla(R[k])), r95[k])
    fila('3 árboles por igual', auc3(regla(R['xgb'] + R['prof'] + R['l127'])), r95['3 árboles por igual'])
    fila('4 árboles por igual (con CatBoost de 95)', auc3(regla(R['xgb'] + R['prof'] + R['l127'] + CAT)), r95['4 árboles por igual (con CatBoost de 95)'])
print('%.0fs' % (time.time() - t0))
