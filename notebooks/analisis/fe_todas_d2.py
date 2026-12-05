"""Sobre envio30 (SEL + D1 + nuevo + psale + D2), en agosto honesto: ¿suman a los LGB las 22 variables de fuera de SEL (sin el
reloj ANTIGUEDAD_PRIMER_DESEM_ENT), como ya las usa cat_todas? El 3 dic, con julio 'rec', daban lo mismo que SEL.
LGB prof y l127 con 5 semillas, solos y en la mezcla tipo envio30 (xgb y cat_todas _fsd2, TabICL de 8 corridas).
Correr desde la raíz del proyecto: python analisis/fe_todas_d2.py"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2

tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
t0 = time.time()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
c3 = cols + salida.NUEVAS + D2COLS
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
print('variables listas %.0fs; %d de fuera de SEL: %s' % (time.time() - t0, len(EXTRA), EXTRA), flush=True)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
R = {k: rk(prob(f'oofL_{k}_fsd2_completo')) for k in ('xgb', 'cat_todas')}
SEM = (42, 7, 2026, 1, 99)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)


def dos(c):
    return {k: np.mean([lgb.train({**LP, 'num_leaves': hj, 'min_child_samples': mc, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), n)
                        .predict(tr.loc[ev, c]) for s in SEM], 0) for k, (hj, mc, n) in (('prof', (63, 100, 300)), ('l127', (127, 60, 400)))}


mz = lambda Q: auc3((R['xgb'] + 2 * R['cat_todas'] + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * t8) / 14)
B = dos(c3); b = mz(B)
print('V0 envio30: prof %.5f, l127 %.5f, mezcla %.5f (h0 %.5f, h1 %.5f)  %.0fs' % (auc3(B['prof'])[0], auc3(B['l127'])[0], *b, time.time() - t0), flush=True)
Q = dos(c3 + EXTRA); r = mz(Q)
print('H1 + 22 de fuera   prof %+.5f (h0 %+.5f, h1 %+.5f) | l127 %+.5f (h0 %+.5f, h1 %+.5f) | mezcla %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
    *(auc3(Q['prof']) - auc3(B['prof'])), *(auc3(Q['l127']) - auc3(B['l127'])), *(r - b), time.time() - t0), flush=True)
