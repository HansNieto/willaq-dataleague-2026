"""Etiqueta de 2 meses como objetivo de entrenamiento (vie 4 dic, ~1:30 pm). julio 'completo' ya mezcla etiquetas de 1 y de 2 meses
y rinde mejor que 'rec'; aquí se prueba alargar a 2 meses también mayo y junio:
  T2(mayo)  = desembolsa en junio o julio  = TARGET(mayo) | TARGET(junio) del mismo cliente
  T2(junio) = desembolsa en julio o agosto = TARGET(junio) | YL(julio) (julio reconstruido a 1 mes, donde existe)
  Si el cliente no está el mes siguiente (sale), T2 = TARGET del mes (no se ve el otro mes).
Se evalúa en agosto honesto (etiqueta de 1 mes) con LGB prof y l127 (3 semillas, variables de envio32), solos, en lugar de
los de envio32 en la mezcla, y como componente extra. Correr desde la raíz del proyecto: python analisis/etiqueta2m.py"""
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

# etiqueta del mes siguiente del mismo cliente (huellas únicas): junio para mayo, YL de julio para junio
u = ~tr.duplicated(['HUELLA', 'MI'], keep=False)
sig = tr.loc[u, ['HUELLA', 'MI']].copy()
sig['ysig'] = np.where(tr.loc[u, 'MI'] == 2, tr.loc[u, 'YL'], tr.loc[u, 'TARGET'])
sig['MI'] -= 1
m = tr[['HUELLA', 'MI']].reset_index().merge(sig, on=['HUELLA', 'MI'], how='left').set_index('index').loc[tr.index]
ysig = m.ysig.where(u)
y1 = Y[a].astype(float)
y2 = y1.copy(); mm = (tr.loc[a, 'MI'] < 2) & ysig[a].notna()
y2[mm] = np.maximum(y1[mm], ysig[a][mm])
for k in (0, 1):
    s = tr.loc[a, 'MI'] == k
    print('mes %d: tasa T1 %.3f -> T2 %.3f (con mes siguiente visible: %.3f de las filas)' % (k, y1[s].mean(), y2[s].mean(), (mm & s).sum() / s.sum()), flush=True)
print('variables listas %.0fs' % (time.time() - t0), flush=True)

LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
CF = dict(prof=(63, 100, 300), l127=(127, 60, 400))
fit = lambda y, k: np.mean([lgb.train({**LP, 'num_leaves': CF[k][0], 'min_child_samples': CF[k][1], 'seed': s},
                                      lgb.Dataset(tr.loc[a, c4], y.astype(int).values), CF[k][2]).predict(tr.loc[ev, c4]) for s in (42, 7, 2026)], 0)
P = {(v, k): fit(y, k) for v, y in (('T1', y1), ('T2', y2)) for k in CF}
for k in CF:
    r1, r2 = auc3(P[('T1', k)]), auc3(P[('T2', k)])
    print('%-5s solo: T1 %.5f | T2 %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)' % (k, r1[0], r2[0], *(r2 - r1)), flush=True)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
X, C = rk(prob('oofL_xgb_fsd2t_completo')), rk(prob('oofL_cat_todas_fsd2_completo'))
mz = lambda pr, l1, extra=0: auc3((X + 2 * C + rk(pr) + 4 * rk(l1) + 6 * t8 + extra) / (14 + (0 if np.isscalar(extra) else 2)))
b = mz(P[('T1', 'prof')], P[('T1', 'l127')])
r = mz(P[('T2', 'prof')], P[('T2', 'l127')])
print('mezcla envio32 (3 semillas): %.5f | con prof y l127 en T2 %+.5f (h0 %+.5f, h1 %+.5f)' % (b[0], *(r - b)), flush=True)
for k in CF:
    e = mz(P[('T1', 'prof')], P[('T1', 'l127')], 2 * rk(P[('T2', k)]))
    print('mezcla + %s T2 con peso 2: %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (k, *(e - b), time.time() - t0), flush=True)
