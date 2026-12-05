"""¿Cuánto aporta cada bloque de variables? (vie 4 dic, ~4 pm; para justificar el modelo en la presentación). Agosto honesto
(mayo-julio 'completo' -> agosto), LightGBM 63 hojas, 300 árboles, 5 semillas, con y sin la regla del ingreso.
Bloques de las 95 variables de producción:
  ORIG  46 originales (las 47 del archivo menos ANTIGUEDAD_PRIMER_DESEM_ENT, que sube 1 cada mes)
  RAT   15 ratios de features.crear_variables (deuda/ingreso, saldo/desembolso, cuotas restantes, ...)
  D1    16 deltas contra el mes anterior del mismo cliente (historia.LAG_VARS)
  D2    16 deltas contra hace 2 meses
  SAL   nuevo (no estaba el mes anterior) y psale (propensión a salir del panel el mes siguiente; salida.py)
Correr desde la raíz, sin CLAVE:  python analisis/bloques_ago.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2
from clave import clave_cliente, marca_ingreso
from features import cargar, huella

assert os.environ.get('CLAVE') != 'k2'
t0 = time.time()
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
raw = [c for c in cargar().columns if c not in ('ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'ANTIGUEDAD_PRIMER_DESEM_ENT')]
RAT = [c for c in d.columns if c not in raw + ['ANTIGUEDAD_PRIMER_DESEM_ENT', 'ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'HUELLA', 'MI']]
tr = L.tr.copy()
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * a1 + 1 * a2
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, E.SEL + D1COLS, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
SAL = list(salida.NUEVAS)
print('bloques: ORIG %d, RAT %d, D1 %d, D2 %d, SAL %d (%.0fs)' % (len(raw), len(RAT), len(D1COLS), len(D2COLS), len(SAL), time.time() - t0), flush=True)
P = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1,
         num_threads=16, num_leaves=63, min_child_samples=100)
V = {'ORIG (46)': raw,
     'ORIG + RAT (61)': raw + RAT,
     'ORIG + D1 (62)': raw + D1COLS,
     'ORIG + D1 + D2 (78)': raw + D1COLS + D2COLS,
     'ORIG + D1 + D2 + SAL (80)': raw + D1COLS + D2COLS + SAL,
     'ORIG + RAT + D1 (77)': raw + RAT + D1COLS,
     'ORIG + RAT + D1 + D2 (93)': raw + RAT + D1COLS + D2COLS,
     'todas: ORIG + RAT + D1 + D2 + SAL (95)': raw + RAT + D1COLS + D2COLS + SAL}
ref = None
print('%-40s %-28s %s' % ('variables', 'sin regla', 'con regla (h0, h1)'))
for nom, c in V.items():
    p = np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), 300).predict(tr.loc[ev, c]) for s in (42, 7, 2026, 1, 99)], 0)
    np.save(E.OUT / ('bloques_%s.npy' % nom.split(' (')[0].replace(' + ', '_').replace(': ', '_').replace(' ', '')), p)
    s0, s1 = auc3(p), auc3(regla(p))
    print('%-40s %.5f (h0 %.5f, h1 %.5f) | %.5f (h0 %.5f, h1 %.5f)' % (nom, *s0, *s1), flush=True)
print('%.0fs' % (time.time() - t0))
