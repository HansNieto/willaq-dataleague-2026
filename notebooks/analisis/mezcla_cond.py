"""Descomposición por salida como COMPONENTE de la mezcla (vie 4 dic, madrugada), en agosto honesto sobre envio29:
  pmix = psale * P(T | sale, x) + (1 - psale) * P(T | se queda, x)
con modelos condicionales fuertes (LGB de 63 hojas, 5 semillas; el de los que salen con menos hojas porque son ~30 mil filas),
entrenados en mayo-julio con la etiqueta 'completo' y SEL + deltas + nuevo + psale. psale = el de salida.py (como envio29).
En agosto, los modelos condicionales usan todo mayo-julio (no hace falta fuera de grupo: agosto no se usa para entrenar).
Se suma pmix (en rango) a la mezcla tipo envio29 con pesos 1-4, y se mira dentro de los que salen y de los que se quedan.
Correr desde la raíz del proyecto: python analisis/mezcla_cond.py"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS

tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
se = tr.loc[ev, 'SALE1'].values
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
dentro = lambda p: (roc_auc_score(yv[se == 1], p[se == 1]), roc_auc_score(yv[se == 0], p[se == 0]))
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
t0 = time.time()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
c2 = cols + salida.NUEVAS
sa = tr.loc[a, 'SALE1'].values
SEM = (42, 7, 2026, 1, 99)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)


def cond(grupo, hojas, mcs, n):
    m = sa == grupo
    return np.mean([lgb.train({**LP, 'num_leaves': hojas, 'min_child_samples': mcs, 'seed': s}, lgb.Dataset(tr.loc[a[m], c2], ya[m]), n)
                    .predict(tr.loc[ev, c2]) for s in SEM], 0)


ps = tr.loc[ev, 'psale'].values
p1 = cond(1, 31, 100, 250); p0 = cond(0, 63, 100, 300)
pmix = ps * p1 + (1 - ps) * p0
print('P(T|sale) dentro de los que salen %.4f | P(T|queda) dentro de los que quedan %.4f | pmix total %.5f (dentro: sale %.4f, queda %.4f)  %.0fs' % (
    dentro(p1)[0], dentro(p0)[1], auc3(pmix)[0], *dentro(pmix), time.time() - t0), flush=True)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
R = {k: rk(prob(f'oofL_{k}_fs_completo')) for k in ('xgb', 'cat_todas', 'prof', 'l127')}
M = R['xgb'] + 2 * R['cat_todas'] + R['prof'] + 4 * R['l127'] + 6 * t8
b = auc3(M / 14)
print('envio29 %.5f (h0 %.5f, h1 %.5f) | dentro: sale %.4f, queda %.4f | spearman con pmix %.4f' % (
    *b, *dentro(M), pd.Series(M).corr(pd.Series(pmix), method='spearman')), flush=True)
q = rk(pmix)
for w in (1, 2, 3, 4, 6):
    r = auc3((M + w * q) / (14 + w))
    print('  + pmix peso %d: %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f) | dentro: sale %.4f, queda %.4f' % (
        w, r[0], *(r - b), *dentro((M + w * q) / (14 + w))), flush=True)
pd.DataFrame({'pmix': pmix, 'p1': p1, 'p0': p0, 'psale': ps}, index=ev).to_parquet(E.OUT / 'oofL_pmix_fs_completo.parquet')
