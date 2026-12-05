"""¿Un modelo simple que no baje lo que tenemos? (vie 4 dic, ~3:55 pm; pedido del usuario: sin la red preentrenada, menos
variables, más fácil de explicar). Agosto honesto (mayo-julio 'completo' -> agosto), todo con la regla del ingreso.
  1. Con las predicciones que ya existen: mezcla de producción (envio33), solo árboles (sin TabICL) y cada modelo solo.
  2. Un solo LightGBM de 63 hojas (300 árboles, 5 semillas) con las k variables más importantes (ganancia en un LightGBM
     con las 95), k = 15, 25, 40, 60 y 95.
Correr desde la raíz, sin CLAVE:  python analisis/simple_ago.py"""
import sys, os, glob, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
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
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
R = {'xgb': g('xgb_fsd2t_completo'), 'cat': g('cat_todas_fsd2_completo'), 'prof': g('prof_fsd2t_completo'),
     'l127': g('l127_fsd2t_completo'), 'tabicl': rk(np.mean([np.load(f) for f in F8], 0))}
ref = auc3(regla((R['xgb'] + 2 * R['cat'] + R['prof'] + 4 * R['l127'] + 6 * R['tabicl']) / 14))
fila = lambda nom, s: print('  %-44s %.5f (h0 %.5f, h1 %.5f)  dif %+.5f' % (nom, *auc3(regla(s)), auc3(regla(s))[0] - ref[0]), flush=True)
print('1. con la regla, agosto honesto (dif contra envio33):')
fila('envio33: 4 arboles + TabICL (1/2/1/4/6)', (R['xgb'] + 2 * R['cat'] + R['prof'] + 4 * R['l127'] + 6 * R['tabicl']) / 14)
fila('solo arboles (xgb 1, cat 2, prof 1, l127 4)', (R['xgb'] + 2 * R['cat'] + R['prof'] + 4 * R['l127']) / 8)
fila('solo arboles por igual', (R['xgb'] + R['cat'] + R['prof'] + R['l127']) / 4)
fila('LightGBM 63 + CatBoost', (R['prof'] + R['cat']) / 2)
for k in R:
    fila('solo ' + k, R[k])

fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
c95 = cols + salida.NUEVAS + D2COLS + EXTRA
P = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1,
         num_threads=16, num_leaves=63, min_child_samples=100)
m = lgb.train({**P, 'seed': 42}, lgb.Dataset(tr.loc[a, c95], ya), 300)
imp = pd.Series(m.feature_importance('gain'), index=c95).sort_values(ascending=False)
imp.to_csv(E.OUT / 'simple_importancia.csv')
print('\n2. LightGBM 63 hojas, 300 árboles, 5 semillas, con la regla (%d variables en total, %.0fs):' % (len(c95), time.time() - t0), flush=True)
for k in (15, 25, 40, 60, 95):
    c = list(imp.index[:k])
    p = np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), 300).predict(tr.loc[ev, c]) for s in (42, 7, 2026, 1, 99)], 0)
    np.save(E.OUT / f'simple_lgb_top{k}.npy', p)
    fila('LightGBM con las %d mejores variables' % k, p)
print('\nlas 25 más importantes:', ', '.join(imp.index[:25]))
print('%.0fs' % (time.time() - t0))
