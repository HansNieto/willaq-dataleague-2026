"""LightGBM ajustado solo con agosto (analisis/tune_ago.py lgb -> experimentos/tune_lgb_mejor.json) en la mezcla de envio22.
1) Agosto honesto con 3 semillas (mayo-julio rec -> agosto), con las rondas que eligió la parada temprana en h0.
2) Mezcla de envio22 (envio17 con cat_aj) poniendo el LGB ajustado en lugar del LGB de 63 hojas (prof) o junto a él.
   Las variantes se miran en h0 y se reportan en h1 (la mitad de clientes que no se usó para ajustar ni para elegir).
Correr desde la raíz del proyecto: python analisis/lgb_ajustado.py
Salida: experimentos/oofL_lgb_aj_d1_rec.parquet"""
import sys, os, time, json; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, Y = L.filas_julio('rec'); COLS = E.SEL + D1COLS
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
f = E.OUT / 'oofL_lgb_aj_d1_rec.parquet'
if not f.exists():
    import lightgbm as lgb
    J = json.load(open(E.OUT / 'tune_lgb_mejor.json'))
    P = dict(objective='binary', verbose=-1, num_threads=16, bagging_freq=1, **J['params'])
    a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values; Xa, Xe = tr.loc[a, COLS], tr.loc[ev, COLS]
    ps = []
    for s in (42, 7, 2026):
        t0 = time.time()
        ps.append(lgb.train({**P, 'seed': s}, lgb.Dataset(Xa, ya, params={'max_bin': P['max_bin']}), J['its']).predict(Xe))
        print('semilla %4d  AUC %.5f  (h0 %.5f  h1 %.5f)  %.0f s' % (s, roc_auc_score(yv, ps[-1]), roc_auc_score(yv[h == 0], ps[-1][h == 0]),
                                                               roc_auc_score(yv[h == 1], ps[-1][h == 1]), time.time() - t0), flush=True)
    pd.Series(np.mean(ps, axis=0), index=ev).rename('p').to_frame().to_parquet(f)

rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev]
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
C = dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat_aj=rk(prob('oofL_cat_aj_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
         lgb_aj=rk(prob('oofL_lgb_aj_d1_rec')), l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), tab=rk(tab))
for k in ('prof', 'lgb_aj'):
    print('%-7s solo: AUC %.5f  h0 %.5f  h1 %.5f' % (k, roc_auc_score(yv, C[k]), roc_auc_score(yv[h == 0], C[k][h == 0]),
                                                     roc_auc_score(yv[h == 1], C[k][h == 1])))


def res(w):
    s = sum(v * C[k] for k, v in w.items()) / sum(w.values())
    return roc_auc_score(yv, s), roc_auc_score(yv[h == 0], s[h == 0]), roc_auc_score(yv[h == 1], s[h == 1])


W22 = dict(xgb=1, cat_aj=2, prof=1, l127=4, tab=3); r22 = res(W22)
print('\nenvio22: AUC %.5f  h0 %.5f  h1 %.5f' % r22)
print('%-40s %9s %9s %9s' % ('receta (diferencia con envio22)', 'agosto', 'h0', 'h1'))
VAR = {'prof -> lgb_aj (peso 1)': dict(xgb=1, cat_aj=2, lgb_aj=1, l127=4, tab=3),
       'prof -> lgb_aj (peso 2)': dict(xgb=1, cat_aj=2, lgb_aj=2, l127=4, tab=3),
       'prof -> lgb_aj (peso 3)': dict(xgb=1, cat_aj=2, lgb_aj=3, l127=4, tab=3),
       'prof 1 + lgb_aj 1': dict(xgb=1, cat_aj=2, prof=1, lgb_aj=1, l127=4, tab=3),
       'prof 1 + lgb_aj 2': dict(xgb=1, cat_aj=2, prof=1, lgb_aj=2, l127=4, tab=3),
       'xgb -> lgb_aj': dict(cat_aj=2, prof=1, lgb_aj=1, l127=4, tab=3),
       'prof -> lgb_aj 2, l127 3': dict(xgb=1, cat_aj=2, lgb_aj=2, l127=3, tab=3),
       'prof -> lgb_aj 2, l127 5': dict(xgb=1, cat_aj=2, lgb_aj=2, l127=5, tab=3)}
for n, w in VAR.items():
    r = res(w)
    print('%-40s %+9.5f %+9.5f %+9.5f' % (n, r[0] - r22[0], r[1] - r22[1], r[2] - r22[2]))
