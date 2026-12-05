"""Como analisis/fe_salida_ago.py, pero con las 3 variables de salida.py (nuevo, psale, pprep; NUEVAS2).
Agosto honesto de los 4 árboles de envio24/envio28 con las variables de salida.py, con las MISMAS semillas y
rondas que sus OOF de producción (analisis/completo_ago.py): prof 10 semillas, l127 10, xgb 3, cat_todas 3. Así la mezcla
tipo envio28 se compara a igualdad de semillas. Salida: experimentos/oofL_<modelo>_fs2_completo.parquet
Correr desde la raíz del proyecto: python analisis/fe_salida_ago2.py"""
import sys, os, json, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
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
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev), pprep=True)
c2 = cols + salida.NUEVAS2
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
    C = E.SEL + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + D1COLS + salida.NUEVAS2
    cats = [c for c in C if c in E.CAT]; Ca, Ce = tr.loc[a, C].copy(), tr.loc[ev, C].copy()
    for c in cats:
        Ca[c] = Ca[c].astype(object).fillna('NA').astype(str); Ce[c] = Ce[c].astype(object).fillna('NA').astype(str)
    return np.mean([CatBoostClassifier(iterations=J['its'], thread_count=16, random_seed=s, verbose=False, **J['params'])
                    .fit(Ca, ya, cat_features=cats).predict_proba(Ce)[:, 1] for s in (42, 7, 2026)], 0)


FN = dict(prof=lambda: lgb_(63, 100, 300), l127=lambda: lgb_(127, 60, 400), xgb=xgb_, cat_todas=cat_)
for k, fn in FN.items():
    f = E.OUT / f'oofL_{k}_fs2_completo.parquet'
    if not f.exists():
        pd.Series(fn(), index=ev).rename('p').to_frame().to_parquet(f)
    r0, r1 = auc3(prob(f'oofL_{k}_fs_completo')), auc3(prob(f'oofL_{k}_fs2_completo'))
    print('%-9s envio29 %.5f (h1 %.5f) | +pprep %.5f (h1 %.5f) | dif %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (k, r0[0], r0[2], r1[0], r1[2], *(r1 - r0), time.time() - t0), flush=True)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
b24 = auc3((sum(w * rk(prob(f'oofL_{k}_completo')) for k, w in W.items()) + 3 * rk((2 * prob('oofL_tabicl_ctx10000_s42_rec')
           + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)) / 11)
for tw in (6, 5, 4):
    m28 = auc3((sum(w * rk(prob(f'oofL_{k}_fs_completo')) for k, w in W.items()) + tw * t8) / (8 + tw))
    m29 = auc3((sum(w * rk(prob(f'oofL_{k}_fs2_completo')) for k, w in W.items()) + tw * t8) / (8 + tw))
    print('TabICL peso %d: envio29 %.5f | con pprep %.5f (h0 %.5f, h1 %.5f) | dif con envio29 %+.5f (h0 %+.5f, h1 %+.5f) | con envio24 %+.5f (h0 %+.5f, h1 %+.5f)' % (
        tw, m28[0], *m29, *(m29 - m28), *(m29 - b24)))
