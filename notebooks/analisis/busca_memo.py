"""Hiperparámetros del LGB que "memoriza" (hoy: 127 hojas, mcs 60, 400 árboles) elegidos por lo que suma a la
MEZCLA de envio17, no por su AUC solo. Agosto honesto (julio limpio), 3 semillas por configuración.
Correr desde la raíz del proyecto. Guarda los OOF como oofL_memo_<conf>_<rondas>_d1_rec.parquet."""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, y = L.filas_julio('rec'); cols = E.SEL + D1COLS
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
ya = y[a].astype(int).values; Xa, Xe = tr.loc[a, cols], tr.loc[ev, cols]
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))

# envio17 en agosto honesto, sin el componente memorizador (peso 4 de 11)
t10 = prob('oofL_tabicl_ctx10000_s42_rec')
tab = rk((2 * t10 + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4)
resto = rk(prob('oofL_xgb_d1x3_rec')) + 2 * rk(prob('oofL_cat_d1_rec')) + rk(prob('oofL_prof300_s10_d1_rec')) + 3 * tab
mez = lambda memo: (resto + 4 * rk(memo)) / 11
ref = auc3(mez(prob('oofL_lgb127_400_s10_d1_rec')))
print('envio17 (l127 con 10 semillas): %.4f  h0 %.4f  h1 %.4f' % ref, flush=True)

base = dict(objective='binary', learning_rate=.05, bagging_fraction=.8, bagging_freq=1, verbose=-1, num_threads=16)
CONF = {  # nombre: (params, checkpoints)
    'l127_m60': (dict(num_leaves=127, min_child_samples=60, feature_fraction=.7, lambda_l2=5), (300, 400, 600)),
    'l127_m20': (dict(num_leaves=127, min_child_samples=20, feature_fraction=.7, lambda_l2=5), (300, 400, 600)),
    'l255_m60': (dict(num_leaves=255, min_child_samples=60, feature_fraction=.7, lambda_l2=5), (200, 300, 500)),
    'l255_m20': (dict(num_leaves=255, min_child_samples=20, feature_fraction=.7, lambda_l2=5), (200, 300, 500)),
    'l511_m40': (dict(num_leaves=511, min_child_samples=40, feature_fraction=.7, lambda_l2=5), (150, 250, 400)),
    'l255_m60_ff5': (dict(num_leaves=255, min_child_samples=60, feature_fraction=.5, lambda_l2=5), (200, 300, 500)),
    'l255_m60_l2_20': (dict(num_leaves=255, min_child_samples=60, feature_fraction=.7, lambda_l2=20), (200, 300, 500)),
}
res = []
for nombre, (P, cps) in CONF.items():
    t = time.time()
    ms = [lgb.train({**base, **P, 'seed': s}, lgb.Dataset(Xa, ya), max(cps)) for s in (42, 7, 2026)]
    for n in cps:
        p = np.mean([m.predict(Xe, num_iteration=n) for m in ms], 0)
        pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_memo_{nombre}_{n}_d1_rec.parquet')
        b = auc3(mez(p))
        res.append((nombre, n, roc_auc_score(yv, p), b[0] - ref[0], b[1] - ref[1], b[2] - ref[2]))
        print('%-15s %4d  solo %.4f  mezcla %+.4f (h0 %+.4f h1 %+.4f)' % res[-1], flush=True)
    print('   %ds' % (time.time() - t), flush=True)
print('\nmejores para la mezcla (vs envio17 con l127 a 10 semillas; estas usan 3 semillas):')
print(pd.DataFrame(res, columns=['conf', 'rondas', 'solo', 'mezcla', 'h0', 'h1']).sort_values('mezcla', ascending=False).head(8).round(4).to_string(index=False))
