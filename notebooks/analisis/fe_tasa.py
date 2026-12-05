"""Ingeniería de variables de negocio, en agosto honesto con julio 'completo' (LGB 63 hojas, 300 árboles, 3 semillas):
  tasa  : exceso de tasa = tasa del cliente - tasa esperada para su perfil (LGB de regresión por validación cruzada de 5
          partes sobre todas las filas; no usa el TARGET). Un cliente que paga caro es blanco de compra de deuda.
  cuota : cuota estimada = saldo vigente / meses pendientes, y cuota / ingreso.
  ambas : las dos.
Correr desde la raíz del proyecto: python analisis/fe_tasa.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
import exp_limpio as L, experimentos as E
from historia import D1COLS

DF = L.DF; tr = L.tr
TASAS = ['TASA_MAXIMA_ACTUAL_ENT', 'TASA_MAX_ENT', 'TASA_MIN_ENT']
PERFIL = [c for c in E.NUMS + E.CAT if c not in TASAS and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + ['MI']
RP = dict(objective='regression', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.8,
          bagging_fraction=.8, bagging_freq=1, verbose=-1, num_threads=16)
nuevas = {}
for t in TASAS:
    ok = DF[t].notna().values; pred = np.full(len(DF), np.nan)
    Xp = DF.loc[ok, PERFIL]; yp = DF.loc[ok, t].values; o = np.zeros(ok.sum())
    for a, b in KFold(5, shuffle=True, random_state=0).split(Xp):
        o[b] = lgb.train(RP, lgb.Dataset(Xp.iloc[a], yp[a]), 300).predict(Xp.iloc[b])
    pred[ok] = o
    nuevas['EXC_' + t] = DF[t].values - pred
    print('%s: R2 del perfil %.3f' % (t, 1 - np.mean((yp - o) ** 2) / np.var(yp)), flush=True)
mp = DF.MESES_PENDIENTES_MAX.clip(lower=1)
nuevas['CUOTA_EST'] = (DF.SALDO_VIGENTE / mp).values
nuevas['CUOTA_INGRESO'] = (DF.SALDO_VIGENTE / mp / DF.INGRESO.where(DF.INGRESO > 0)).values
N = pd.DataFrame(nuevas, index=DF.index)
for c in N: tr[c] = N.loc[tr.index, c]

idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
LP = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
          bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
base = E.SEL + D1COLS
VAR = dict(base=base, tasa=base + [c for c in N if c.startswith('EXC_')], cuota=base + ['CUOTA_EST', 'CUOTA_INGRESO'],
           ambas=base + list(N))
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
R = {}
for n, cols in VAR.items():
    t0 = time.time()
    p = np.mean([lgb.train({**LP, 'seed': s}, lgb.Dataset(tr.loc[a, cols], ya), 300).predict(tr.loc[ev, cols]) for s in (42, 7, 2026)], 0)
    R[n] = auc3(p); pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_fe_{n}_completo.parquet')
    print('%-6s %.5f  dif %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (n, R[n][0], *(R[n] - R['base']), time.time() - t0), flush=True)
