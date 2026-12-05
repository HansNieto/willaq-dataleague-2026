"""Agosto honesto (mayo-julio -> agosto) de los 4 modelos de árboles de envio23, con julio 'completo' en vez de 'rec'
(exp_limpio.filas_julio). Mismos parámetros, rondas y semillas que sus OOF de 'rec':
  xgb      : XGB Optuna, 340 rondas, 3 semillas              (analisis/oof3.py)
  cat_todas: CatBoost ajustado, 77 variables, 3 semillas     (analisis/cat_todas.py)
  prof     : LGB 63 hojas, 300 rondas, 10 semillas
  l127     : LGB 127 hojas, 400 rondas, 10 semillas
OJO al leer el resultado: en agosto, 'completo' sale algo PESIMISTA, porque deja fuera las filas 'ambiguo' de julio
(clientes con TARGET de agosto = 1) y porque julio es el último mes. La simulación del final (filtro 'rec' aplicado a
junio con su etiqueta verdadera) daba −0.0038 por modelo.
Correr desde la raíz del proyecto: python analisis/completo_ago.py
Salida: experimentos/oofL_<modelo>_completo.parquet"""
import sys, os, json, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, Y = L.filas_julio('completo'); cols = E.SEL + D1COLS
a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
S10 = (42, 7, 2026, 1, 99, 123, 5, 11, 13, 17)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5,
          verbose=-1, num_threads=16)


def xgb_():
    PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    dx = xgb.DMatrix(tr.loc[a, cols], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev, cols], enable_categorical=True)
    return np.mean([xgb.train({**PX, 'seed': s}, dx, 340).predict(de) for s in (42, 7, 2026)], 0)


def lgb_(hojas, mcs, n):
    P = {**LP, 'num_leaves': hojas, 'min_child_samples': mcs}
    return np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, cols], ya), n).predict(tr.loc[ev, cols]) for s in S10], 0)


def cat_todas_():
    from catboost import CatBoostClassifier
    J = json.load(open(E.OUT / 'tune_cat_mejor.json'))
    C = E.SEL + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + D1COLS
    cats = [c for c in C if c in E.CAT]; Ca, Ce = tr.loc[a, C].copy(), tr.loc[ev, C].copy()
    for c in cats:
        Ca[c] = Ca[c].astype(object).fillna('NA').astype(str); Ce[c] = Ce[c].astype(object).fillna('NA').astype(str)
    return np.mean([CatBoostClassifier(iterations=J['its'], thread_count=16, random_seed=s, verbose=False, **J['params'])
                    .fit(Ca, ya, cat_features=cats).predict_proba(Ce)[:, 1] for s in (42, 7, 2026)], 0)


REC = dict(xgb='oofL_xgb_d1x3_rec', cat_todas='oofL_cat_todas_d1_rec', prof='oofL_prof300_s10_d1_rec', l127='oofL_lgb127_400_s10_d1_rec')
FN = dict(xgb=xgb_, prof=lambda: lgb_(63, 100, 300), l127=lambda: lgb_(127, 60, 400), cat_todas=cat_todas_)
auc3 = lambda s: np.array([roc_auc_score(yv, s), roc_auc_score(yv[h == 0], s[h == 0]), roc_auc_score(yv[h == 1], s[h == 1])])
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
NEW = {}
print('%-10s %8s %8s %8s | %8s  (solo; rec -> completo)' % ('modelo', 'rec', 'completo', 'dif', 'h1 dif'))
for k in ('prof', 'l127', 'xgb', 'cat_todas'):
    f = E.OUT / f'oofL_{k}_completo.parquet'
    if not f.exists():
        t0 = time.time(); pd.Series(FN[k](), index=ev).rename('p').to_frame().to_parquet(f)
    NEW[k] = prob(f'oofL_{k}_completo')
    r0, r1 = auc3(prob(REC[k])), auc3(NEW[k])
    print('%-10s %.5f %.5f %+.5f | %+.5f' % (k, r0[0], r1[0], r1[0] - r0[0], r1[2] - r0[2]), flush=True)

rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
tab = rk((2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
m23 = (sum(w * rk(prob(REC[k])) for k, w in W.items()) + 3 * tab) / 11
m24 = (sum(w * rk(NEW[k]) for k, w in W.items()) + 3 * tab) / 11
m24s = sum(w * rk(NEW[k]) for k, w in W.items()) / 8
r23, r24, r24s = auc3(m23), auc3(m24), auc3(m24s)
print('\nmezcla envio23 (todo rec)              %.5f (h0 %.5f, h1 %.5f)' % tuple(r23))
print('envio24 = árboles completo + TabICL rec %.5f (%+.5f; h0 %+.5f, h1 %+.5f)' % (r24[0], *(r24 - r23)))
print('solo los 4 árboles completo (sin TabICL) %.5f (%+.5f; h0 %+.5f, h1 %+.5f)' % (r24s[0], *(r24s - r23)))
