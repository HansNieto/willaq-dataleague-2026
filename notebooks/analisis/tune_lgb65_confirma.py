"""Confirma con 10 semillas las configuraciones que eligió analisis/tune_lgb65.py (vie 4 dic, ~5:10 pm). Agosto honesto, con
la regla, 65 variables; AUC cada 100 árboles hasta el máximo dado. La base (envio41) va siempre primero.
Uso, desde la raíz y sin CLAVE:  python analisis/tune_lgb65_confirma.py hojas,mcs,ff,lr,arboles_max [...]"""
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
quitar = set(open(E.OUT / 'quitar_k65.txt', encoding='utf-8').read().split())
c65 = [c for c in cols + salida.NUEVAS + D2COLS + EXTRA if c not in quitar]
assert len(c65) == 65
Xa, Xe = tr.loc[a, c65], tr.loc[ev, c65]
print('datos listos (%.0fs)' % (time.time() - t0), flush=True)
LP = dict(objective='binary', bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
SEM = (42, 7, 2026, 1, 99, 123, 5, 11, 13, 17)
CONF = [(63, 100, .7, .05, 400)] + [tuple(float(v) for v in c.split(',')) for c in sys.argv[1:]]
res = []
for hojas, mcs, ff, lr, N in CONF:
    hojas, mcs, N = int(hojas), int(mcs), int(N)
    M = [lgb.train({**LP, 'learning_rate': lr, 'num_leaves': hojas, 'min_child_samples': mcs, 'feature_fraction': ff, 'seed': s},
                   lgb.Dataset(Xa, ya), N) for s in SEM]
    for n in range(100, N + 1, 100):
        r = (hojas, mcs, ff, lr, n, *auc3(regla(np.mean([m.predict(Xe, num_iteration=n) for m in M], 0))))
        res.append(r)
        print('hojas %3d mcs %3d ff %.1f lr %.3f árboles %4d: %.5f (h0 %.5f, h1 %.5f)' % r, flush=True)
    print('  [%.0fs]' % (time.time() - t0), flush=True)
pd.DataFrame(res, columns=['hojas', 'mcs', 'ff', 'lr', 'arboles', 'total', 'h0', 'h1']).to_csv(E.OUT / 'tune_lgb65_confirma.csv', index=False)
print('fin %.0fs' % (time.time() - t0))
