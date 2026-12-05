"""Objetivo de ranking por pares en agosto honesto (vie 4 dic, madrugada). Técnica nueva en el proyecto.
XGBoost rank:pairwise (pérdida logística por pares = RankNet) optimiza el orden de los pares positivo-negativo, que es lo que
mide el AUC. Grupos (qid) = mes, o trozos al azar de ~2000 filas dentro de cada mes (pares más locales). Parámetros de
xgb_optuna, variables de envio29 (SEL + deltas + nuevo + psale), 3 semillas. Solo y en la mezcla tipo envio29 (peso 1 y 2,
o reemplazando al XGB binario).
Correr desde la raíz del proyecto: python analisis/ranking.py"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb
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
t0 = time.time()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
c2 = cols + salida.NUEVAS
mi = tr.loc[a, 'MI'].values
print('variables listas  %.0fs' % (time.time() - t0), flush=True)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
R = {k: rk(prob(f'oofL_{k}_fs_completo')) for k in ('xgb', 'cat_todas', 'prof', 'l127')}
M = R['xgb'] + 2 * R['cat_todas'] + R['prof'] + 4 * R['l127'] + 6 * t8
b = auc3(M / 14)
print('envio29 (agosto) %.5f (h0 %.5f, h1 %.5f); xgb binario solo %.5f' % (*b, auc3(R['xgb'])[0]), flush=True)
de = xgb.DMatrix(tr.loc[ev, c2], enable_categorical=True)


def rank_xgb(trozo, pares, n=500):
    rng = np.random.RandomState(0)
    q = mi * 1000 + (0 if trozo == 0 else rng.randint(0, max(1, (mi == 0).sum() // trozo), len(mi)))
    o = np.argsort(q, kind='stable')
    dx = xgb.DMatrix(tr.loc[a, c2].iloc[o], ya[o], qid=q[o], enable_categorical=True)
    P = {**E.p_xgb_optuna(), 'objective': 'rank:pairwise', 'lambdarank_pair_method': 'mean', 'lambdarank_num_pair_per_sample': pares,
         'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    return np.mean([xgb.train({**P, 'seed': s}, dx, n).predict(de) for s in (42, 7, 2026)], 0)


for nombre, trozo, pares, n in (('qid=mes, 8 pares', 0, 8, 500), ('trozos 2000, 8 pares', 2000, 8, 500), ('qid=mes, 32 pares', 0, 32, 500)):
    p = rank_xgb(trozo, pares, n); r = auc3(p); q = rk(p)
    sp = pd.Series(q).corr(pd.Series(M), method='spearman')
    m1, m2 = auc3((M + q) / 15), auc3((M + 2 * q) / 16)
    mr = auc3((M - R['xgb'] + q) / 14)
    print('%-22s solo %.5f (h0 %.5f, h1 %.5f) sp %.4f | +peso1 %+.5f (h0 %+.5f, h1 %+.5f) | +peso2 %+.5f (h0 %+.5f, h1 %+.5f) | en lugar de xgb %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        nombre, *r, sp, *(m1 - b), *(m2 - b), *(mr - b), time.time() - t0), flush=True)
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_rank_{trozo}_{pares}_fs_completo.parquet')
