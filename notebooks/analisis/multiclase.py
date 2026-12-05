"""Etiqueta de 4 clases con la salida de la base (información que solo existe en entrenamiento): 0 queda y no toma,
1 queda y toma, 2 sale y no toma, 3 sale y toma. El modelo aprende P(clase | x) y se usa P(T=1) = P(1) + P(3).
Mismo LGB de 63 hojas que prof (300 rondas, 3 semillas) en agosto honesto con julio 'completo', contra el binario.
Correr desde la raíz del proyecto: python analisis/multiclase.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
s1 = np.nan_to_num(tr.loc[a, 'SALE1'].values, nan=0.0).astype(int)
y4 = ya + 2 * s1
P = dict(learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1,
         lambda_l2=5, verbose=-1, num_threads=16)
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
R = {k: rk(prob(f'oofL_{k}_completo')) for k in W}
G = E.OUT / 'gpu'
full = rk((np.load(G / 'tabicl_ago_completo_sel_ctx0_s7.npy') + np.load(G / 'tabicl_ago_completo_sel_d1_ctx0_s7.npy')) / 2)
m26 = lambda Q: (Q['xgb'] + 2 * Q['cat_todas'] + Q['prof'] + 4 * Q['l127'] + 6 * full) / 14
b = auc3(m26(R)); dura = auc3(prob('oofL_prof3_dura_completo'))
print('envio26 %.5f (h0 %.5f, h1 %.5f) | prof binario 3 semillas %.5f (h1 %.5f)' % (*b, dura[0], dura[2]))
t0 = time.time()
for n in (300, 500):
    f = E.OUT / f'oofL_prof3_multi{n}_completo.parquet'
    if not f.exists():
        pp = np.mean([lgb.train({**P, 'objective': 'multiclass', 'num_class': 4, 'seed': s}, lgb.Dataset(tr.loc[a, cols], y4), n)
                      .predict(tr.loc[ev, cols]) for s in (42, 7, 2026)], 0)
        pd.Series(pp[:, 1] + pp[:, 3], index=ev).rename('p').to_frame().to_parquet(f)
        pd.Series(pp[:, 2] + pp[:, 3], index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_prof3_multi{n}_sale_completo.parquet')
    p = prob(f'oofL_prof3_multi{n}_completo'); r = auc3(p); mz = auc3(m26({**R, 'prof': rk(p)}))
    ps = prob(f'oofL_prof3_multi{n}_sale_completo'); s = tr.SALE1[ev].values; ok = np.isfinite(s)
    print('multi %d rondas: solo %.5f (h0 %.5f, h1 %.5f), vs binario %+.5f (h1 %+.5f) | en la mezcla en lugar de prof %+.5f (h0 %+.5f, h1 %+.5f) | AUC de salida %.4f  %.0fs' % (
        n, *r, r[0] - dura[0], r[2] - dura[2], *(mz - b), roc_auc_score(s[ok], ps[ok]), time.time() - t0), flush=True)
