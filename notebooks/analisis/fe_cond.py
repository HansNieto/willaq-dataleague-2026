"""Propensiones condicionales a la salida como variables (vie 4 dic, madrugada), en agosto honesto sobre envio29:
  pT_s1 = P(TARGET | sale el mes siguiente, x): LGB entrenado solo con filas que salen (SALE1 = 1)
  pT_s0 = P(TARGET | se queda, x): LGB entrenado solo con filas que se quedan
  pmix  = psale * pT_s1 + (1 - psale) * pT_s0
Dentro de los que salen, la mezcla tiene AUC ~0.54 (el maestro que sabe quién sale llega a 0.70): un modelo dedicado a ellos
podría ordenar mejor ese grupo. Fuera de grupo por cliente (5 grupos por huella sobre mayo-julio con SALE1 conocido): ninguna
fila usa a su propio cliente; agosto y las filas sin SALE1 usan los modelos entrenados con todo mayo-julio.
Correr desde la raíz del proyecto: python analisis/fe_cond.py"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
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
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
c2 = cols + salida.NUEVAS
yall = pd.Series(Y[a].astype(float).values, index=a)       # etiqueta de entrenamiento ('completo') de mayo-julio
filas = a[tr.loc[a, 'SALE1'].notna().values]                 # mayo-julio con SALE1 conocido y etiqueta
destino = tr.index.difference(filas)
S = tr.loc[filas, 'SALE1'].values.astype(int); yy = yall[filas].values.astype(int)
P = dict(objective='binary', learning_rate=.05, num_leaves=31, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8,
         bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
fit = lambda X, y, n: [lgb.train({**P, 'seed': s}, lgb.Dataset(X, y), n) for s in (42, 7)]
pred = lambda ms, X: np.mean([m.predict(X) for m in ms], 0)
for nombre, grupo, n in (('pT_s1', 1, 200), ('pT_s0', 0, 300)):
    out = pd.Series(np.nan, index=tr.index)
    for itr, ite in GroupKFold(5).split(filas, groups=tr.loc[filas, 'HUELLA'].values):
        sel = itr[S[itr] == grupo]
        out[filas[ite]] = pred(fit(tr.loc[filas[sel], c2], yy[sel], n), tr.loc[filas[ite], c2])
    sel = np.where(S == grupo)[0]
    out[destino] = pred(fit(tr.loc[filas[sel], c2], yy[sel], n), tr.loc[destino, c2])
    tr[nombre] = out.values
tr['pmix'] = tr.psale * tr.pT_s1 + (1 - tr.psale) * tr.pT_s0
se = tr.loc[ev, 'SALE1'].values
for c in ('pT_s1', 'pT_s0', 'pmix', 'psale'):
    v = tr.loc[ev, c].values
    print('%-6s agosto: AUC %.5f | dentro de los que salen %.4f | dentro de los que quedan %.4f' % (
        c, roc_auc_score(yv, v), roc_auc_score(yv[se == 1], v[se == 1]), roc_auc_score(yv[se == 0], v[se == 0])), flush=True)
print('variables listas  %.0fs' % (time.time() - t0), flush=True)

t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
R = {k: rk(prob(f'oofL_{k}_fs_completo')) for k in ('xgb', 'cat_todas')}
SEM = (42, 7, 2026, 1, 99)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)


def dos(c):
    return {k: np.mean([lgb.train({**LP, 'num_leaves': hj, 'min_child_samples': mc, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), n)
                        .predict(tr.loc[ev, c]) for s in SEM], 0) for k, (hj, mc, n) in (('prof', (63, 100, 300)), ('l127', (127, 60, 400)))}


mz = lambda Q: auc3((R['xgb'] + 2 * R['cat_todas'] + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * t8) / 14)
B = dos(c2); b = mz(B)
print('V0 envio29: prof %.5f, l127 %.5f, mezcla %.5f (h0 %.5f, h1 %.5f)  %.0fs' % (auc3(B['prof'])[0], auc3(B['l127'])[0], *b, time.time() - t0), flush=True)
for n, extra in (('F1 pT_s1 + pT_s0', ['pT_s1', 'pT_s0']), ('F2 + pmix', ['pT_s1', 'pT_s0', 'pmix']), ('F3 solo pmix', ['pmix'])):
    Q = dos(c2 + extra); r = mz(Q)
    print('%-18s prof %+.5f (h0 %+.5f, h1 %+.5f) | l127 %+.5f (h0 %+.5f, h1 %+.5f) | mezcla %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        n, *(auc3(Q['prof']) - auc3(B['prof'])), *(auc3(Q['l127']) - auc3(B['l127'])), *(r - b), time.time() - t0), flush=True)
