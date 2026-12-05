"""¿Un LightGBM más simple de explicar, con resultados parecidos? (vie 4 dic, ~4:40 pm; el usuario pide un modelo más
interpretable, con menos variables y un solo modelo). Agosto honesto (mayo-julio 'completo' -> agosto), con la regla.
Árboles más chicos (menos hojas = interacciones de menor orden, más fáciles de leer con SHAP) y menos variables (las K más
útiles de experimentos/podar_importancia.csv, ordenadas con la mitad h0). Para cada uno se entrena hasta N árboles y se
mira el AUC cada 100: el número de árboles se elige con h0 y se reporta h1 (honesto).
Correr desde la raíz, sin CLAVE:  python analisis/lgb_simple_ago.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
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
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
c95 = cols + salida.NUEVAS + D2COLS + EXTRA
imp = pd.read_csv(E.OUT / 'podar_importancia.csv', index_col=0)
orden = list(imp.index)   # de más a menos útil (h0)
print('datos listos (%.0fs)' % (time.time() - t0), flush=True)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
print('%-34s %6s %-10s %s' % ('modelo', 'árbol.', 'elegido h0', 'con regla: total (h0, h1)'))
for K in (65, 30):
    c = [v for v in c95 if v in set(orden[:K])]
    for hojas, mcs, N in ((63, 100, 300), (15, 100, 1500), (7, 100, 2500), (3, 100, 4000)):
        M = [lgb.train({**LP, 'num_leaves': hojas, 'min_child_samples': mcs, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), N)
             for s in (42, 7, 2026, 1, 99)]
        X = tr.loc[ev, c]; res = {}
        for n in range(100, N + 1, 100):
            res[n] = auc3(regla(np.mean([m.predict(X, num_iteration=n) for m in M], 0)))
        n_h0 = max(res, key=lambda n: res[n][1])
        print('%-34s %6d %-10s %.5f (h0 %.5f, h1 %.5f)   [%.0fs]' % ('%d variables, %d hojas' % (K, hojas), n_h0, '', *res[n_h0],
                                                                    time.time() - t0), flush=True)
