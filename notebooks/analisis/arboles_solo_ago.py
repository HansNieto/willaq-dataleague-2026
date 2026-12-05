"""Ensamble solo de árboles (sin TabICL) + regla del ingreso (vie 4 dic, ~4 pm; el usuario: "es probable que eso haya hecho
la mayoría de equipos"). Agosto honesto. Prueba pesos entre XGBoost, CatBoost, LightGBM 63 y LightGBM 127 (0-3 cada uno), y
la versión con los árboles promediados de las 5 versiones de envio35 (analisis/finales_70.py). Correr desde la raíz, sin CLAVE:
  python analisis/arboles_solo_ago.py"""
import sys, os, glob, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
from clave import clave_cliente, marca_ingreso
from features import huella

d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
ev = d.index[d.MI == 3]; y = d.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * a1 + 1 * a2
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
R = {'xgb': g('xgb_fsd2t_completo'), 'cat': g('cat_todas_fsd2_completo'), 'prof': g('prof_fsd2t_completo'), 'l127': g('l127_fsd2t_completo')}
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
T8 = rk(np.mean([np.load(f) for f in F8], 0))
ref = auc3(regla((R['xgb'] + 2 * R['cat'] + R['prof'] + 4 * R['l127'] + 6 * T8) / 14))
print('envio33 (con TabICL): %.5f (h0 %.5f, h1 %.5f)' % tuple(ref))
res = []
for w in itertools.product(range(4), repeat=4):
    if sum(w) == 0: continue
    s = sum(wi * R[k] for wi, k in zip(w, R)) / sum(w)
    res.append((*w, *auc3(regla(s))))
T = pd.DataFrame(res, columns=list(R) + ['auc', 'h0', 'h1']).sort_values('auc', ascending=False)
T['dif'] = T.auc - ref[0]
print('\nsolo árboles + regla, mejores 10 combinaciones de pesos (y pesos iguales):')
print(T.head(10).to_string(index=False, float_format=lambda v: '%.5f' % v))
print(T[(T.xgb == 1) & (T.cat == 1) & (T.prof == 1) & (T.l127 == 1)].to_string(index=False, header=False, float_format=lambda v: '%.5f' % v))
A = {}
for v, f in (('k2', 'k2'), ('k2sm', 'k2_sinmarca'), ('hsm', 'huella_sinmarca'), ('d1x', 'huella_d1x')):
    Q = np.load(E.OUT / f'clave_ago_{f}.npz'); A[v] = {k: rk(Q[k]) for k in ('xgb', 'prof', 'l127')}
M = {k: rk(np.mean([R[k]] + [A[v][k] for v in A], 0)) for k in ('xgb', 'prof', 'l127')}
for nom, s in (('árboles de 5 versiones + cat, por igual', (M['xgb'] + R['cat'] + M['prof'] + M['l127']) / 4),
               ('árboles de 5 versiones + cat, 2/2/1/1', (2 * M['xgb'] + 2 * R['cat'] + M['prof'] + M['l127']) / 6)):
    x = auc3(regla(s)); print('%-42s %.5f (h0 %.5f, h1 %.5f)  dif %+.5f' % (nom, *x, x[0] - ref[0]))
