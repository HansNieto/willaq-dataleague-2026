"""XGBoost que "memoriza" (profundo, hojas chicas) con deltas, medido por lo que suma a la MEZCLA de envio17.
Agosto honesto (julio limpio), 3 semillas. Correr desde la raíz del proyecto."""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, y = L.filas_julio('rec'); cols = E.SEL + D1COLS
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
ya = y[a].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))

t10 = prob('oofL_tabicl_ctx10000_s42_rec')
tab = rk((2 * t10 + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)
C = dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
         l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), tab=tab)
W17 = dict(xgb=1, cat=2, prof=1, l127=4, tab=3)
v17 = sum(W17[k] * C[k] for k in W17) / 11
ref = auc3(v17)
print('envio17: %.4f  h0 %.4f  h1 %.4f' % ref, flush=True)

dx = xgb.DMatrix(tr.loc[a, cols], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev, cols], enable_categorical=True)
base = dict(objective='binary:logistic', tree_method='hist', max_cat_to_onehot=1, nthread=16, verbosity=0, eta=.05,
            subsample=.8, colsample_bytree=.7, reg_lambda=5)
CONF = {'d10_mcw5': (dict(max_depth=10, min_child_weight=5), (200, 300, 500)),
        'd12_mcw2': (dict(max_depth=12, min_child_weight=2), (150, 250, 400)),
        'lossguide255': (dict(grow_policy='lossguide', max_leaves=255, max_depth=0, min_child_weight=5), (200, 300, 500))}
for nombre, (P, cps) in CONF.items():
    t = time.time()
    ms = [xgb.train({**base, **P, 'seed': s}, dx, max(cps)) for s in (42, 7, 2026)]
    for n in cps:
        p = np.mean([m.predict(de, iteration_range=(0, n)) for m in ms], 0)
        pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_xmemo_{nombre}_{n}_d1_rec.parquet')
        r = rk(p)
        add2 = auc3((11 * v17 + 2 * r) / 13)                                        # sumarlo con peso 2
        rep = auc3((v17 * 11 - 4 * C['l127'] + 4 * r) / 11)                          # en lugar del LGB 127
        print('%-13s %4d solo %.4f | +peso2 %+.4f (%+.4f/%+.4f) | en vez de l127 %+.4f (%+.4f/%+.4f)' % (
            nombre, n, roc_auc_score(yv, p), add2[0] - ref[0], add2[1] - ref[1], add2[2] - ref[2],
            rep[0] - ref[0], rep[1] - ref[1], rep[2] - ref[2]), flush=True)
    print('   %ds' % (time.time() - t), flush=True)
