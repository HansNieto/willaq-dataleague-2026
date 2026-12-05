"""Número de árboles de los LGB y del XGB de envio32 dentro de la mezcla (vie 4 dic, mediodía). analisis/arboles_vs_meses.py
mostró que, con las variables de envio32 (~111), cada LGB solo rinde más con menos árboles que en producción (prof óptimo 200
contra 300; l127 óptimo 150 contra 400, −0.0026 solo) y que el óptimo crece con los meses de datos (jun-jul → may-jul: prof
150 → 200, l127 100 → 150). Aquí, con las semillas de producción (LGB 10, XGB 3), se entrena una vez hasta el máximo y se
predice agosto en cada corte (LightGBM/XGBoost son secuenciales: el corte en n reproduce el modelo de n árboles).
Comprueba que el corte de producción reproduce oofL_<m>_fsd2t_completo y mide la mezcla de envio32 en cada combinación.
Salida: experimentos/arboles_mezcla.npz (predicciones por corte). Correr desde la raíz del proyecto."""
import sys, os, time, glob, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2

t0 = time.time()
tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
c2 = cols + salida.NUEVAS + D2COLS + EXTRA
print('variables listas %.0fs (%d variables)' % (time.time() - t0, len(c2)), flush=True)
S10 = (42, 7, 2026, 1, 99, 123, 5, 11, 13, 17)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
CORTES = dict(prof=[100, 150, 200, 250, 300], l127=[100, 150, 200, 250, 300, 400], xgb=[150, 200, 250, 300, 340])
PROD = dict(prof=300, l127=400, xgb=340)
arch = E.OUT / 'arboles_mezcla.npz'
P = dict(np.load(arch)) if arch.exists() else {}
for k, (hojas, mcs) in dict(prof=(63, 100), l127=(127, 60)).items():
    if f'{k}_{PROD[k]}' in P: continue
    acc = {n: 0 for n in CORTES[k]}
    for s in S10:
        m = lgb.train({**LP, 'num_leaves': hojas, 'min_child_samples': mcs, 'seed': s}, lgb.Dataset(tr.loc[a, c2], ya), max(CORTES[k]))
        for n in CORTES[k]: acc[n] = acc[n] + m.predict(tr.loc[ev, c2], num_iteration=n) / len(S10)
    P.update({f'{k}_{n}': v for n, v in acc.items()}); np.savez(arch, **P)
    print('%s listo %.0fs' % (k, time.time() - t0), flush=True)
if 'xgb_340' not in P:
    PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    dx = xgb.DMatrix(tr.loc[a, c2], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev, c2], enable_categorical=True)
    acc = {n: 0 for n in CORTES['xgb']}
    for s in (42, 7, 2026):
        m = xgb.train({**PX, 'seed': s}, dx, max(CORTES['xgb']))
        for n in CORTES['xgb']: acc[n] = acc[n] + m.predict(de, iteration_range=(0, n)) / 3
    P.update({f'xgb_{n}': v for n, v in acc.items()}); np.savez(arch, **P)
    print('xgb listo %.0fs' % (time.time() - t0), flush=True)

for k in ('prof', 'l127', 'xgb'):
    ref = prob(f'oofL_{k}_fsd2t_completo')
    print('%-5s corte de producción %d contra oofL: dif máx %.2e | solo: %s' % (
        k, PROD[k], np.abs(P[f'{k}_{PROD[k]}'] - ref).max(), ' '.join('%d:%.5f' % (n, auc3(P[f'{k}_{n}'])[0]) for n in CORTES[k])), flush=True)

F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
t8 = rk(np.mean([np.load(f) for f in F8], 0)); C = rk(prob('oofL_cat_todas_fsd2_completo'))
R = {key: rk(v) for key, v in P.items()}
mz = lambda x, p, l: auc3((R[f'xgb_{x}'] + 2 * C + R[f'prof_{p}'] + 4 * R[f'l127_{l}'] + 6 * t8) / 14)
base = mz(340, 300, 400)
print('\nmezcla envio32 (xgb 340, prof 300, l127 400): %.5f (h0 %.5f, h1 %.5f)' % tuple(base))
res = []
for x, p, l in itertools.product(CORTES['xgb'], CORTES['prof'], CORTES['l127']):
    d = mz(x, p, l) - base
    res.append((min(d[1], d[2]), d[0], d[1], d[2], x, p, l))
print('mejores 12 por la menor ganancia de las dos mitades:')
for r in sorted(res, reverse=True)[:12]:
    print('  xgb %3d prof %3d l127 %3d: %+.5f (h0 %+.5f, h1 %+.5f)' % (r[4], r[5], r[6], r[1], r[2], r[3]))
print('solo l127 (xgb 340, prof 300):', ' '.join('%d:%+.5f' % (l, (mz(340, 300, l) - base)[0]) for l in CORTES['l127']))
print('solo prof (xgb 340, l127 400):', ' '.join('%d:%+.5f' % (p, (mz(340, p, 400) - base)[0]) for p in CORTES['prof']))
print('solo xgb (prof 300, l127 400):', ' '.join('%d:%+.5f' % (x, (mz(x, 300, 400) - base)[0]) for x in CORTES['xgb']))
print('%.0fs' % (time.time() - t0))
