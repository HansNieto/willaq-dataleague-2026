"""Pseudo-etiquetas transductivas en agosto honesto (vie 4 dic, madrugada). Técnica nueva en el proyecto.
Pseudo-etiqueta q de cada fila de agosto = mezcla de PROBABILIDADES de los componentes de envio29 entrenados en mayo-julio
(pesos de la receta: xgb 1, cat 2, prof 1, l127 4, TabICL 6). Los LGB (prof y l127, 5 semillas, objetivo cross_entropy) se
entrenan con mayo-julio (etiqueta real) + las filas de agosto de los OTROS 4 grupos de clientes (etiqueta q, peso w) y predicen
el grupo restante (5 grupos por huella): ninguna fila ve su propia pseudo-etiqueta. En el final sería igual con septiembre.
Se compara contra los mismos LGB sin pseudo-etiquetas, solos y en la mezcla tipo envio29 (reemplazando prof y l127).
Correr desde la raíz del proyecto: python analisis/pseudo.py"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS

tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(float).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
t0 = time.time()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
c2 = cols + salida.NUEVAS
Xa, Xe = tr.loc[a, c2], tr.loc[ev, c2]
print('variables listas  %.0fs' % (time.time() - t0), flush=True)

P = {k: prob(f'oofL_{k}_fs_completo') for k in ('xgb', 'cat_todas', 'prof', 'l127')}
ptab = np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0)
q = (P['xgb'] + 2 * P['cat_todas'] + P['prof'] + 4 * P['l127'] + 6 * ptab) / 14
R = {k: rk(v) for k, v in P.items()}; t8 = rk(ptab)
base = auc3((R['xgb'] + 2 * R['cat_todas'] + R['prof'] + 4 * R['l127'] + 6 * t8) / 14)
print('pseudo-etiqueta q (mezcla de probabilidades): AUC %.5f, media %.4f (tasa real %.4f) | mezcla envio29 por ranking %.5f (h0 %.5f, h1 %.5f)' % (
    auc3(q)[0], q.mean(), yv.mean(), *base), flush=True)

SEM = (42, 7, 2026, 1, 99)
LP = dict(objective='cross_entropy', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5,
          verbose=-1, num_threads=16)
MOD = {'prof': (63, 100, 300), 'l127': (127, 60, 400)}
grupos = list(GroupKFold(5).split(ev, groups=tr.loc[ev, 'HUELLA'].values))


def sin_pseudo():
    return {k: np.mean([lgb.train({**LP, 'num_leaves': hj, 'min_child_samples': mc, 'seed': s}, lgb.Dataset(Xa, ya), n).predict(Xe)
                        for s in SEM], 0) for k, (hj, mc, n) in MOD.items()}


def con_pseudo(w, qq):
    out = {k: np.zeros(len(ev)) for k in MOD}
    for itr, ite in grupos:
        X = pd.concat([Xa, Xe.iloc[itr]]); yy = np.r_[ya, qq[itr]]; ww = np.r_[np.ones(len(ya)), np.full(len(itr), w)]
        for k, (hj, mc, n) in MOD.items():
            out[k][ite] = np.mean([lgb.train({**LP, 'num_leaves': hj, 'min_child_samples': mc, 'seed': s}, lgb.Dataset(X, yy, weight=ww), n)
                                   .predict(Xe.iloc[ite]) for s in SEM], 0)
    return out


mz = lambda Q: auc3((R['xgb'] + 2 * R['cat_todas'] + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * t8) / 14)
B = sin_pseudo(); b = mz(B)
print('sin pseudo: prof %.5f, l127 %.5f, mezcla %.5f (h0 %.5f, h1 %.5f)  %.0fs' % (auc3(B['prof'])[0], auc3(B['l127'])[0], *b, time.time() - t0), flush=True)
for n, w, qq in (('pseudo w=1', 1., q), ('pseudo w=0.5', .5, q), ('pseudo w=1 duro', 1., (rk(q) > 1 - ya.mean()).astype(float))):
    Q = con_pseudo(w, qq); r = mz(Q)
    print('%-16s prof %+.5f (h0 %+.5f, h1 %+.5f) | l127 %+.5f (h0 %+.5f, h1 %+.5f) | mezcla %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        n, *(auc3(Q['prof']) - auc3(B['prof'])), *(auc3(Q['l127']) - auc3(B['l127'])), *(r - b), time.time() - t0), flush=True)
    pd.DataFrame(Q, index=ev).to_parquet(E.OUT / f'oofL_pseudo_{n.replace(" ", "_").replace("=", "")}.parquet')
