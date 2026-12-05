"""¿Los deltas solo sirven para septiembre? (vie 4 dic, ~4:20 pm; pregunta del usuario: tal vez los deltas aprendieron algo
propio del mes y para otro mes ya no sirvan). Dos pruebas:
  1. Tasa de TARGET según si la variable subió, bajó o quedó igual contra el mes anterior, en junio, julio ('completo') y
     agosto por separado: si el patrón es del cliente y no del mes, se repite en los tres.
  2. Lo que suman los deltas de 1 mes (D1) a un LightGBM (63 hojas, 300 árboles, 5 semillas, sin la regla) en dos meses que
     el modelo no vio: julio (entrenado con mayo-junio) y agosto (entrenado con mayo-julio).
Correr desde la raíz, sin CLAVE:  python analisis/deltas_meses.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS
from features import cargar, huella

assert os.environ.get('CLAVE') != 'k2'
t0 = time.time()
d = E.df; tr = L.tr
idx, Y = L.filas_julio('completo')
mi = tr.loc[idx, 'MI'].values
raw = [c for c in cargar().columns if c not in ('ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'ANTIGUEDAD_PRIMER_DESEM_ENT')]
RAT = [c for c in d.columns if c not in raw + ['ANTIGUEDAD_PRIMER_DESEM_ENT', 'ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'HUELLA', 'MI']]
MES = {1: 'junio', 2: 'julio', 3: 'agosto'}

print('1. Tasa de TARGET (desembolsa el mes siguiente) según el cambio contra el mes anterior, mismo cliente')
for v in ('D1_MTOUSO_TARJETA_RCC', 'D1_NROENT_DIR_CONSUMO_RCC_3M', 'D1_SALCAP_TOT_RCC', 'D1_SOW_ENT'):
    print('\n  %s' % v)
    print('    %-8s %18s %18s %18s %18s' % ('mes', 'bajó', 'igual', 'subió', 'sin historia'))
    for m, nom in MES.items():
        f = idx[mi == m]; x = tr.loc[f, v].values; yy = Y[f].astype(float).values
        g = np.select([np.isnan(x), x < 0, x == 0], ['sin historia', 'bajó', 'igual'], 'subió')
        cel = []
        for k in ('bajó', 'igual', 'subió', 'sin historia'):
            s = g == k
            cel.append('%5.1f%% (%4.1f%% filas)' % (100 * yy[s].mean(), 100 * s.mean()) if s.sum() else '—')
        print('    %-8s %18s %18s %18s %18s' % (nom, *cel))

print('\n2. Lo que suman los deltas de 1 mes en meses que el modelo no vio (LightGBM, sin la regla)  (%.0fs)' % (time.time() - t0), flush=True)
P = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1,
         num_threads=16, num_leaves=63, min_child_samples=100)
for m in (2, 3):
    a = idx[mi < m]; ya = Y[a].astype(int).values
    ev = idx[mi == m]; y = Y[ev].astype(int).values
    h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
    auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
    r = {}
    for nom, c in (('originales + ratios', raw + RAT), ('+ deltas de 1 mes', raw + RAT + D1COLS)):
        p = np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), 300).predict(tr.loc[ev, c]) for s in (42, 7, 2026, 1, 99)], 0)
        r[nom] = auc3(p)
    dd = r['+ deltas de 1 mes'] - r['originales + ratios']
    print('  %-7s (entrena %s): sin deltas %.5f | con deltas %.5f | suma %+.5f (h0 %+.5f, h1 %+.5f)  (%.0fs)' % (
        MES[m], 'mayo-junio' if m == 2 else 'mayo-julio', r['originales + ratios'][0], r['+ deltas de 1 mes'][0], *dd, time.time() - t0), flush=True)
