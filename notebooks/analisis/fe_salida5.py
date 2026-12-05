"""Sobre las variables de envio29 (nuevo + psale), en agosto honesto:
  V1 + pprep : propensión a salir ANTES del vencimiento (SALE1 = 1 con MESES_PENDIENTES_MAX >= 2). Los que salen así tienen
               TARGET ~0.6 (compra de deuda / crédito nuevo); los que salen por vencimiento natural (pendientes = 1), ~0.32.
  V2 psale5  : psale con 5 semillas en vez de 2 (menos ruido en la variable).
LGB prof y LGB 127 hojas (5 semillas), solos y en la mezcla tipo envio29 (xgb y cat con nuevo + psale, TabICL de 8 corridas).
Correr desde la raíz del proyecto: python analisis/fe_salida5.py"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS

tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
t0 = time.time()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]; dest = tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev)
salida.agrega(tr, cols, fs, dest)                                    # nuevo, psale (2 semillas), como envio29
ps2 = tr.psale.copy()
salida.agrega(tr, cols, fs, dest, semillas=(42, 7, 2026, 1, 99)); tr['psale5'] = tr.psale; tr['psale'] = ps2
# pprep: salir antes del vencimiento natural
tr['_prep'] = ((tr.SALE1 == 1) & (tr.MESES_PENDIENTES_MAX >= 2)).astype(float).where(tr.SALE1.notna())
tmp = tr[list(dict.fromkeys(['MI', 'HUELLA'] + cols))].copy(); tmp['SALE1'] = tr['_prep']
salida.agrega(tmp, cols, fs, dest); tr['pprep'] = tmp.psale
s = tr._prep[ev].values; ok = np.isfinite(s)
print('pprep: tasa %.3f, AUC en agosto %.4f; psale5 vs psale spearman %.4f  (%.0fs)' % (
    np.nanmean(tr._prep[fs]), roc_auc_score(s[ok], tr.pprep[ev].values[ok]), tr.psale5[ev].corr(tr.psale[ev], method='spearman'), time.time() - t0), flush=True)

t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
R = {k: rk(prob(f'oofL_{k}_fs_completo')) for k in ('xgb', 'cat_todas')}
SEM = (42, 7, 2026, 1, 99)


def dos(c):
    return {k: np.mean([lgb.train({**LP, 'num_leaves': hj, 'min_child_samples': mc, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), n)
                        .predict(tr.loc[ev, c]) for s in SEM], 0) for k, (hj, mc, n) in (('prof', (63, 100, 300)), ('l127', (127, 60, 400)))}


mz = lambda Q: auc3((R['xgb'] + 2 * R['cat_todas'] + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * t8) / 14)
base = dos(cols + ['nuevo', 'psale']); b = mz(base)
print('V0 nuevo+psale: prof %.5f, l127 %.5f, mezcla %.5f (h0 %.5f, h1 %.5f)' % (auc3(base['prof'])[0], auc3(base['l127'])[0], *b), flush=True)
for n, extra in (('V1 +pprep', ['nuevo', 'psale', 'pprep']), ('V2 psale5', ['nuevo', 'psale5'])):
    Q = dos(cols + extra); r = mz(Q)
    print('%-10s prof %+.5f (h1 %+.5f), l127 %+.5f (h1 %+.5f) | mezcla %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        n, *(auc3(Q['prof']) - auc3(base['prof']))[[0, 2]], *(auc3(Q['l127']) - auc3(base['l127']))[[0, 2]], *(r - b), time.time() - t0), flush=True)
