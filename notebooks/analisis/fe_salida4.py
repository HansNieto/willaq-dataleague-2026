"""Variantes de la propensión a salir (salida.py) en agosto honesto, con 'nuevo' siempre incluido. LGB prof y LGB 127 hojas
(5 semillas cada uno), solos y en la mezcla tipo envio28 (los dos cambiados a la vez):
  a  psale de salida.py (LGB 63 hojas sobre SEL + deltas, 2 semillas)
  b  psale con las 77 variables (SEL + 22 de fuera + deltas)
  c  a + psale2: salir dentro de 2 meses (no estar en t+2), aprendido solo con filas que tienen t+2 (mayo y junio)
Correr desde la raíz del proyecto: python analisis/fe_salida4.py   (usa 8 hilos para convivir con otros procesos)"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr.copy(); cols = E.SEL + D1COLS
TODAS = E.SEL + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8)
t0 = time.time()
tr['nuevo'] = np.where(tr.MI == 0, np.nan, tr['D1_SALCAP_TOT_RCC'].isna().astype(float))


def propension(nombre, etiqueta, filas, c, destino):
    ys = etiqueta[filas].astype(int).values; q = np.zeros(len(filas)); P = {**LP, 'num_leaves': 63, 'min_child_samples': 100}
    for i, j in GroupKFold(5).split(filas, ys, tr.loc[filas, 'HUELLA'].values):
        q[j] = np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[filas[i], c], ys[i]), 300).predict(tr.loc[filas[j], c]) for s in (42, 7)], 0)
    tr[nombre] = np.nan; tr.loc[filas, nombre] = q
    tr.loc[destino, nombre] = np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[filas, c], ys), 300).predict(tr.loc[destino, c]) for s in (42, 7)], 0)


fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]; dest = tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev)
propension('psale', tr.SALE1, fs, cols, dest)
propension('psale_b', tr.SALE1, fs, TODAS, dest)
# salir dentro de 2 meses: no estar en t+2 (huella única); se conoce para mayo (julio) y junio (agosto)
uni = ~tr.duplicated(['HUELLA', 'MI'], keep=False)
esta = set(zip(tr.HUELLA[uni], tr.MI[uni]))
sale2 = pd.Series([np.nan if m >= 2 else float((hh, m + 2) not in esta) for hh, m in zip(tr.HUELLA, tr.MI)], index=tr.index).where(uni)
f2 = tr.index[sale2.notna()]
propension('psale2', sale2, f2, cols, tr.index.difference(f2))
s = tr.SALE1[ev].values; ok = np.isfinite(s)
print('AUC de salida en agosto: psale %.4f, psale_b %.4f | tasa de salida a 2 meses %.3f  (%.0fs)' % (
    roc_auc_score(s[ok], tr.loc[ev, 'psale'].values[ok]), roc_auc_score(s[ok], tr.loc[ev, 'psale_b'].values[ok]), sale2.mean(), time.time() - t0), flush=True)

t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
R = {k: rk(prob(f'oofL_{k}_completo')) for k in ('xgb', 'cat_todas')}
SEM = (42, 7, 2026, 1, 99)


def dos(c):
    return {k: np.mean([lgb.train({**LP, 'num_leaves': hj, 'min_child_samples': mc, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), n)
                        .predict(tr.loc[ev, c]) for s in SEM], 0) for k, (hj, mc, n) in (('prof', (63, 100, 300)), ('l127', (127, 60, 400)))}


mz = lambda Q: auc3((R['xgb'] + 2 * R['cat_todas'] + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * t8) / 14)
base = dos(cols); b = mz(base)
print('sin variables nuevas: prof %.5f, l127 %.5f, mezcla %.5f (h0 %.5f, h1 %.5f)' % (auc3(base['prof'])[0], auc3(base['l127'])[0], *b), flush=True)
for n, extra in (('a', ['nuevo', 'psale']), ('b', ['nuevo', 'psale_b']), ('c', ['nuevo', 'psale', 'psale2'])):
    Q = dos(cols + extra); r = mz(Q)
    print('%s %-24s prof %+.5f (h1 %+.5f), l127 %+.5f (h1 %+.5f) | mezcla %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        n, '+'.join(extra), *(auc3(Q['prof']) - auc3(base['prof']))[[0, 2]], *(auc3(Q['l127']) - auc3(base['l127']))[[0, 2]], *(r - b), time.time() - t0), flush=True)
