"""¿La mezcla por ranking de envio32 ordena bien ENTRE segmentos? (vie 4 dic, mediodía). El promedio de rankings no calibra:
si a igual puntaje un segmento tiene más positivos que otro, mover ese segmento sube el AUC global sin tocar el orden interno.
Agosto honesto, mezcla de envio32 (árboles a semillas de producción + TabICL de 8 corridas). Segmentos:
  nuevo   sin fila el mes anterior (sin deltas D1)
  psale   propensión a salir el mes siguiente (salida.agrega, como en los árboles), en quintiles
Prueba: regresión logística chica  TARGET ~ logit(rank) + segmento + logit(rank):segmento,  ajustada en una mitad de clientes
y evaluada en la otra (h0 -> h1 y h1 -> h0). Correr desde la raíz del proyecto: python analisis/calibra_segmentos.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS

tr = L.tr.copy(); ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
ago = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
R = dict(xgb=ago('xgb_fsd2t_completo'), cat=ago('cat_todas_fsd2_completo'), prof=ago('prof_fsd2t_completo'), l127=ago('l127_fsd2t_completo'),
         tab=rk(np.mean([np.load(f) for f in F8], 0)))
W = dict(xgb=1, cat=2, prof=1, l127=4, tab=6)
b = sum(W[k] * R[k] for k in W) / sum(W.values())
print('mezcla envio32: %.5f' % roc_auc_score(yv, b), flush=True)

cols = E.SEL + D1COLS
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
nuevo = tr.loc[ev, 'nuevo'].fillna(0).values.astype(float)
psale = tr.loc[ev, 'psale'].values
q = pd.qcut(psale, 5, labels=False)
z = np.log(rk(b) / (1 - rk(b) + 1e-9) + 1e-9)

# diagnóstico: tasa observada contra la esperada por el puntaje, por segmento (residuo medio de un ajuste sin segmentos)
lr0 = LogisticRegression(C=1e6).fit(z[:, None], yv); e0 = lr0.predict_proba(z[:, None])[:, 1]
print('\nsegmento        filas   tasa  esperada  AUC dentro')
for nom, m in [('nuevo=1', nuevo == 1), ('nuevo=0', nuevo == 0)] + [('psale q%d' % k, q == k) for k in range(5)]:
    print('%-12s %7d  %.3f   %.3f    %.4f' % (nom, m.sum(), yv[m].mean(), e0[m].mean(), roc_auc_score(yv[m], b[m])))


def cruzado(Xs):
    p = np.zeros(len(yv))
    for a in (0, 1):
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xs[h == a], yv[h == a])
        p[h != a] = lr.decision_function(Xs[h != a])
    return np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])


base = np.array([roc_auc_score(yv, b), roc_auc_score(yv[h == 0], b[h == 0]), roc_auc_score(yv[h == 1], b[h == 1])])
Q = np.eye(5)[q][:, 1:]
pruebas = {
    'solo logit(rank)': z[:, None],
    '+ nuevo': np.column_stack([z, nuevo, z * nuevo]),
    '+ psale (quintiles)': np.column_stack([z, Q, z[:, None] * Q]),
    '+ psale (lineal)': np.column_stack([z, psale, z * psale]),
    '+ nuevo + psale': np.column_stack([z, nuevo, z * nuevo, psale, z * psale]),
}
print('\nregresión cruzada por mitades, diferencia contra la mezcla (h0 = evaluado en h0, ajustado en h1):')
for k, Xs in pruebas.items():
    d = cruzado(Xs) - base
    print('  %-22s %+.5f (h0 %+.5f, h1 %+.5f)' % (k, *d), flush=True)
