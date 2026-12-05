"""¿Se puede ajustar más el modelo simple? (vie 4 dic, 5 pm; envio41 = un LightGBM de 65 variables + regla sacó 0.727676 en
el público). Agosto honesto, con la regla, las mismas 65 variables. Por el tiempo (cierre 6 pm), un cambio a la vez desde la
base de envio41 (63 hojas, min_child_samples 100, feature_fraction 0.7, lr 0.05, 300 árboles): ff 0.5, mcs 200 y 50,
lr 0.025, 127 y 31 hojas. 3 semillas, AUC cada 100 árboles. Se elige con la mitad h0 y se reporta h1 (honesto).
Guarda experimentos/tune_lgb65.csv después de cada configuración. Correr desde la raíz, sin CLAVE:  python analisis/tune_lgb65.py"""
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
CONF = [(63, 100, .7, .05, 600),    # base = envio41
        (63, 100, .5, .05, 600), (63, 200, .7, .05, 600), (63, 100, .7, .025, 1200),
        (127, 100, .7, .05, 500), (63, 50, .7, .05, 600), (31, 100, .7, .05, 800)]
res = []
for hojas, mcs, ff, lr, N in CONF:
    M = [lgb.train({**LP, 'learning_rate': lr, 'num_leaves': hojas, 'min_child_samples': mcs, 'feature_fraction': ff, 'seed': s},
                   lgb.Dataset(Xa, ya), N) for s in (42, 7, 2026)]
    for n in range(100, N + 1, 100):
        res.append((hojas, mcs, ff, lr, n, *auc3(regla(np.mean([m.predict(Xe, num_iteration=n) for m in M], 0)))))
    b = max([r for r in res if r[:4] == (hojas, mcs, ff, lr)], key=lambda r: r[6])
    print('hojas %3d mcs %3d ff %.1f lr %.3f -> mejor en h0 con %4d árboles: %.5f (h0 %.5f, h1 %.5f)  [%.0fs]' % (*b, time.time() - t0),
          flush=True)
    R = pd.DataFrame(res, columns=['hojas', 'mcs', 'ff', 'lr', 'arboles', 'total', 'h0', 'h1'])
    R.to_csv(E.OUT / 'tune_lgb65.csv', index=False)
base = R[(R.hojas == 63) & (R.mcs == 100) & (R.ff == 0.7) & (R.lr == 0.05) & (R.arboles == 300)].iloc[0]
print('\nbase (envio41, 3 semillas, 300 árboles): %.5f (h0 %.5f, h1 %.5f)' % (base.total, base.h0, base.h1))
print('las 6 mejores según h0 (h1 = honesto):')
for _, r in R.sort_values('h0', ascending=False).head(6).iterrows():
    print('  hojas %3d mcs %3d ff %.1f lr %.3f árboles %4d: %.5f (h0 %.5f, h1 %.5f)  h1 vs base %+.5f' % (
        r.hojas, r.mcs, r.ff, r.lr, r.arboles, r.total, r.h0, r.h1, r.h1 - base.h1))
print('%.0fs' % (time.time() - t0))
