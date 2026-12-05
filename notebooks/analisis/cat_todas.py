"""CatBoost ajustado (mismos parámetros que cat_aj) con TODAS las variables: SEL (39, elegidas para XGB) + las 22 de fuera
(sin el reloj ANTIGUEDAD_PRIMER_DESEM_ENT) + 16 deltas = 77. Con LGB las 77 daban lo mismo que SEL; CatBoost es el
único componente que mejoró al ajustarlo. Agosto honesto con 3 semillas, y mezcla de envio22 con h0 para mirar y h1 para
reportar. Correr desde la raíz del proyecto: python analisis/cat_todas.py
Salida: experimentos/oofL_cat_todas_d1_rec.parquet"""
import sys, os, time, json; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, Y = L.filas_julio('rec')
COLS = E.SEL + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + D1COLS
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
f = E.OUT / 'oofL_cat_todas_d1_rec.parquet'
print('variables:', len(COLS), flush=True)
if not f.exists():
    from catboost import CatBoostClassifier
    J = json.load(open(E.OUT / 'tune_cat_mejor.json'))
    a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
    cats = [c for c in COLS if c in E.CAT]; Ca, Ce = tr.loc[a, COLS].copy(), tr.loc[ev, COLS].copy()
    for c in cats:
        Ca[c] = Ca[c].astype(object).fillna('NA').astype(str); Ce[c] = Ce[c].astype(object).fillna('NA').astype(str)
    ps = []
    for s in (42, 7, 2026):
        t0 = time.time()
        m = CatBoostClassifier(iterations=J['its'], thread_count=16, random_seed=s, verbose=False, **J['params'])
        ps.append(m.fit(Ca, ya, cat_features=cats).predict_proba(Ce)[:, 1])
        print('semilla %4d  AUC %.5f  (h0 %.5f  h1 %.5f)  %.0f s' % (s, roc_auc_score(yv, ps[-1]), roc_auc_score(yv[h == 0], ps[-1][h == 0]),
                                                               roc_auc_score(yv[h == 1], ps[-1][h == 1]), time.time() - t0), flush=True)
    pd.Series(np.mean(ps, axis=0), index=ev).rename('p').to_frame().to_parquet(f)

rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev]
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
C = dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat_aj=rk(prob('oofL_cat_aj_d1_rec')), cat_todas=rk(prob('oofL_cat_todas_d1_rec')),
         prof=rk(prob('oofL_prof300_s10_d1_rec')), l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), tab=rk(tab))
for k in ('cat_aj', 'cat_todas'):
    print('%-9s solo: AUC %.5f  h0 %.5f  h1 %.5f' % (k, roc_auc_score(yv, C[k]), roc_auc_score(yv[h == 0], C[k][h == 0]),
                                                       roc_auc_score(yv[h == 1], C[k][h == 1])))


def res(w):
    s = sum(v * C[k] for k, v in w.items()) / sum(w.values())
    return roc_auc_score(yv, s), roc_auc_score(yv[h == 0], s[h == 0]), roc_auc_score(yv[h == 1], s[h == 1])


W22 = dict(xgb=1, cat_aj=2, prof=1, l127=4, tab=3); r22 = res(W22)
print('\nenvio22: AUC %.5f  h0 %.5f  h1 %.5f' % r22)
print('%-40s %9s %9s %9s' % ('receta (diferencia con envio22)', 'agosto', 'h0', 'h1'))
VAR = {'cat_aj -> cat_todas (peso 2)': dict(xgb=1, cat_todas=2, prof=1, l127=4, tab=3),
       'cat_aj 1 + cat_todas 1': dict(xgb=1, cat_aj=1, cat_todas=1, prof=1, l127=4, tab=3),
       'cat_aj 2 + cat_todas 1': dict(xgb=1, cat_aj=2, cat_todas=1, prof=1, l127=4, tab=3),
       'cat_aj 2 + cat_todas 2': dict(xgb=1, cat_aj=2, cat_todas=2, prof=1, l127=4, tab=3),
       'xgb -> cat_todas': dict(cat_aj=2, cat_todas=1, prof=1, l127=4, tab=3)}
for n, w in VAR.items():
    r = res(w)
    print('%-40s %+9.5f %+9.5f %+9.5f' % (n, r[0] - r22[0], r[1] - r22[1], r[2] - r22[2]))
