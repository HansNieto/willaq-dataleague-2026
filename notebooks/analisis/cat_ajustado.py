"""CatBoost ajustado (analisis/tune_ago.py cat -> experimentos/tune_cat_mejor.json) en la mezcla de envio17.
1) Agosto honesto con 3 semillas (mayo-julio rec -> agosto), mismas iteraciones que eligió la parada temprana en h0.
2) Mezcla de envio17 cambiando cat_sel_d1 por el ajustado. Los pesos se miran en h0 y se reportan en h1 (la mitad de
   clientes que no se usó ni para ajustar CatBoost ni para elegir pesos).
Correr desde la raíz del proyecto: python analisis/cat_ajustado.py
Salida: experimentos/oofL_cat_aj_d1_rec.parquet"""
import sys, os, time, json; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, Y = L.filas_julio('rec'); COLS = E.SEL + D1COLS
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
f = E.OUT / 'oofL_cat_aj_d1_rec.parquet'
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
C = dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), cat_aj=rk(prob('oofL_cat_aj_d1_rec')),
         prof=rk(prob('oofL_prof300_s10_d1_rec')), l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), tab=rk(tab))
for k in ('cat', 'cat_aj'):
    print('%-7s solo: AUC %.5f  h0 %.5f  h1 %.5f' % (k, roc_auc_score(yv, C[k]), roc_auc_score(yv[h == 0], C[k][h == 0]),
                                                     roc_auc_score(yv[h == 1], C[k][h == 1])))


def res(w):
    s = sum(v * C[k] for k, v in w.items()) / sum(w.values())
    return roc_auc_score(yv, s), roc_auc_score(yv[h == 0], s[h == 0]), roc_auc_score(yv[h == 1], s[h == 1])


W17 = dict(xgb=1, cat=2, prof=1, l127=4, tab=3); r17 = res(W17)
print('\nenvio17: AUC %.5f  h0 %.5f  h1 %.5f' % r17)
print('%-44s %9s %9s %9s' % ('receta (diferencia con envio17)', 'agosto', 'h0', 'h1'))
VAR = {'cat -> cat_aj, mismo peso 2': dict(xgb=1, cat_aj=2, prof=1, l127=4, tab=3),
       'cat -> cat_aj con peso 3': dict(xgb=1, cat_aj=3, prof=1, l127=4, tab=3),
       'cat -> cat_aj con peso 4': dict(xgb=1, cat_aj=4, prof=1, l127=4, tab=3),
       'cat_aj 3, sin xgb': dict(cat_aj=3, prof=1, l127=4, tab=3),
       'cat 1 + cat_aj 2': dict(xgb=1, cat=1, cat_aj=2, prof=1, l127=4, tab=3),
       'cat_aj 2 + cat 2 (suma, no reemplaza)': dict(xgb=1, cat=2, cat_aj=2, prof=1, l127=4, tab=3)}
for n, w in VAR.items():
    r = res(w)
    print('%-44s %+9.5f %+9.5f %+9.5f' % (n, r[0] - r17[0], r[1] - r17[1], r[2] - r17[2]))
