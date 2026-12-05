"""Variables nuevas ligadas al mecanismo de salida de la base (agosto honesto, julio 'completo', LGB prof de 3 semillas):
  nuevo : el cliente no estaba el mes anterior (1/0; NaN en mayo, que no tiene mes anterior)
  venc  : meses al vencimiento natural = PLAZO_MESES_MIN_ORI - MESES_VIG_CREORI_MIN, y MESES_PENDIENTES_MAX / PLAZO_PROM_MESES_ENT
  psale : propensión a salir el mes siguiente (LGB con validación cruzada por cliente en entrenamiento; en agosto, el modelo
          entrenado con mayo-julio). Se aprende con TODAS las filas con SALE1 conocido, también las que 'completo' deja fuera.
Con MESES_PENDIENTES_MAX = 1 sale el 93% (vencimiento natural; TARGET 0.32); con 2 o más, los que salen tienen TARGET ~0.6
(prepago, casi siempre con un crédito nuevo). Cada variante se mide sola y en la mezcla tipo envio28 (en lugar de prof).
Correr desde la raíz del proyecto: python analisis/fe_salida.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import glob
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
P = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8,
         bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
t0 = time.time()

# variables
tr['nuevo'] = np.where(tr.MI == 0, np.nan, tr['D1_SALCAP_TOT_RCC'].isna().astype(float))
tr['venc'] = tr.PLAZO_MESES_MIN_ORI - tr.MESES_VIG_CREORI_MIN
tr['pend_rel'] = tr.MESES_PENDIENTES_MAX / tr.PLAZO_PROM_MESES_ENT.replace(0, np.nan)
# propensión a salir: filas de mayo-julio con SALE1 conocido (todas, no solo 'completo')
s_rows = tr.index[(tr.MI < 3) & tr.SALE1.notna()]; ys = tr.SALE1[s_rows].astype(int).values
Ps = {**P, 'num_leaves': 63, 'min_child_samples': 100}
tr['psale'] = np.nan
q = np.zeros(len(s_rows))
for i, j in GroupKFold(5).split(s_rows, ys, tr.loc[s_rows, 'HUELLA'].values):
    q[j] = np.mean([lgb.train({**Ps, 'seed': s}, lgb.Dataset(tr.loc[s_rows[i], cols], ys[i]), 300).predict(tr.loc[s_rows[j], cols]) for s in (42, 7)], 0)
tr.loc[s_rows, 'psale'] = q
otras = tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev)          # sin SALE1 en entrenamiento, y agosto
tr.loc[otras, 'psale'] = np.mean([lgb.train({**Ps, 'seed': s}, lgb.Dataset(tr.loc[s_rows, cols], ys), 300).predict(tr.loc[otras, cols]) for s in (42, 7)], 0)
s = tr.SALE1[ev].values; ok = np.isfinite(s)
print('psale: AUC de salida en agosto %.4f  (%.0fs)' % (roc_auc_score(s[ok], tr.loc[ev, 'psale'].values[ok]), time.time() - t0), flush=True)

W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
R = {k: rk(prob(f'oofL_{k}_completo')) for k in W}
t8 = np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0)
m28 = lambda Q: (Q['xgb'] + 2 * Q['cat_todas'] + Q['prof'] + 4 * Q['l127'] + 6 * rk(t8)) / 14
b = auc3(m28(R)); print('mezcla tipo envio28 %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
VAR = {'base': [], 'nuevo': ['nuevo'], 'venc': ['venc', 'pend_rel'], 'psale': ['psale'], 'todo': ['nuevo', 'venc', 'pend_rel', 'psale']}
ref = None
for n, extra in VAR.items():
    c = cols + extra
    p = np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), 300).predict(tr.loc[ev, c]) for s in (42, 7, 2026)], 0)
    r = auc3(p); ref = r if ref is None else ref; mz = auc3(m28({**R, 'prof': rk(p)}))
    print('%-6s solo %.5f (h0 %.5f, h1 %.5f) | vs base %+.5f (h1 %+.5f) | en la mezcla en lugar de prof: %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        n, *r, r[0] - ref[0], r[2] - ref[2], *(mz - b), time.time() - t0), flush=True)
