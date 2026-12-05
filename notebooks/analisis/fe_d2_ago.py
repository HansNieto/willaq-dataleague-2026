"""Agosto honesto de los 4 árboles de envio29 + deltas a 2 meses (historia.agregar_d2: D2_<var> = t − t−2 de las 16 variables
de LAG_VARS), con las MISMAS semillas y rondas que sus OOF de producción (prof 10 semillas, l127 10, xgb 3, cat_todas 3).
La prueba rápida (fe_manana.py G, 5 semillas, solo LGB) dio +0.00031 en la mezcla (h0 +0.00035, h1 +0.00026).
Salida: experimentos/oofL_<modelo>_fsd2_completo.parquet. Compara contra envio29 (oofL_<modelo>_fs_completo).
Correr desde la raíz del proyecto: python analisis/fe_d2_ago.py"""
import sys, os, json, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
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
c2 = cols + salida.NUEVAS + D2COLS
print('variables listas  %.0fs' % (time.time() - t0), flush=True)
S10 = (42, 7, 2026, 1, 99, 123, 5, 11, 13, 17)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)


def lgb_(hojas, mcs, n):
    P = {**LP, 'num_leaves': hojas, 'min_child_samples': mcs}
    return np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, c2], ya), n).predict(tr.loc[ev, c2]) for s in S10], 0)


def xgb_():
    PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    dx = xgb.DMatrix(tr.loc[a, c2], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev, c2], enable_categorical=True)
    return np.mean([xgb.train({**PX, 'seed': s}, dx, 340).predict(de) for s in (42, 7, 2026)], 0)


def cat_():
    from catboost import CatBoostClassifier
    J = json.load(open(E.OUT / 'tune_cat_mejor.json'))
    C = E.SEL + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + D1COLS + salida.NUEVAS + D2COLS
    cats = [c for c in C if c in E.CAT]; Ca, Ce = tr.loc[a, C].copy(), tr.loc[ev, C].copy()
    for c in cats:
        Ca[c] = Ca[c].astype(object).fillna('NA').astype(str); Ce[c] = Ce[c].astype(object).fillna('NA').astype(str)
    return np.mean([CatBoostClassifier(iterations=J['its'], thread_count=16, random_seed=s, verbose=False, **J['params'])
                    .fit(Ca, ya, cat_features=cats).predict_proba(Ce)[:, 1] for s in (42, 7, 2026)], 0)


FN = dict(prof=lambda: lgb_(63, 100, 300), l127=lambda: lgb_(127, 60, 400), xgb=xgb_, cat_todas=cat_)
for k, fn in FN.items():
    f = E.OUT / f'oofL_{k}_fsd2_completo.parquet'
    if not f.exists():
        pd.Series(fn(), index=ev).rename('p').to_frame().to_parquet(f)
    r0, r1 = auc3(prob(f'oofL_{k}_fs_completo')), auc3(prob(f'oofL_{k}_fsd2_completo'))
    print('%-9s envio29 %.5f | + D2 %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (k, r0[0], r1[0], *(r1 - r0), time.time() - t0), flush=True)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
for tw in (6, 5, 4):
    m29 = auc3((sum(w * rk(prob(f'oofL_{k}_fs_completo')) for k, w in W.items()) + tw * t8) / (8 + tw))
    m30 = auc3((sum(w * rk(prob(f'oofL_{k}_fsd2_completo')) for k, w in W.items()) + tw * t8) / (8 + tw))
    print('TabICL peso %d: envio29 %.5f | + D2 %.5f (h0 %.5f, h1 %.5f) | dif %+.5f (h0 %+.5f, h1 %+.5f)' % (tw, m29[0], *m30, *(m30 - m29)), flush=True)
for k in W:   # D2 solo en un árbol a la vez
    m = auc3((sum(w * rk(prob(f'oofL_{j}_{"fsd2" if j == k else "fs"}_completo')) for j, w in W.items()) + 6 * t8) / 14)
    m29 = auc3((sum(w * rk(prob(f'oofL_{j}_fs_completo')) for j, w in W.items()) + 6 * t8) / 14)
    print('  D2 solo en %-9s: dif %+.5f (h0 %+.5f, h1 %+.5f)' % (k, *(m - m29)), flush=True)
