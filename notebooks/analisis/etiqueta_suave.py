"""Etiquetas suaves con información privilegiada (destilación tipo LUPI), en agosto honesto con julio 'completo'.
Idea: el 15% de las filas sale de la base el mes siguiente (SALE1) y ahí la tasa de TARGET es ~0.55 contra ~0.12 de las que
se quedan. SALE1 se conoce en entrenamiento (presencia en el corte siguiente) pero NO en septiembre. Un 'maestro' que sí ve
SALE1 estima q = P(T | x, SALE1) sin ver la fila (validación cruzada por cliente). El 'alumno' aprende solo con x, pero con
la etiqueta y' = a*q + (1-a)*T: el mismo objetivo en promedio, P(T | x), con mucho menos ruido (Rao-Blackwell).
Se mide el LGB de 63 hojas (prof: 300 rondas, sin cambiar nada más) con y' contra el mismo LGB con la etiqueta dura,
con las mismas semillas; solo y dentro de la mezcla de envio26 (en lugar de prof). Lo que vale es h1.
Correr desde la raíz del proyecto: python analisis/etiqueta_suave.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
P = dict(learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1,
         lambda_l2=5, verbose=-1, num_threads=16)
SEM = (42, 7, 2026)
t0 = time.time()

# 1) maestro: x + SALE1, validación cruzada de 5 grupos por cliente (huella), 2 semillas
fq = E.OUT / 'suave_maestro_ago.parquet'
if fq.exists():
    q = pd.read_parquet(fq).q.reindex(a).values
else:
    Xm = tr.loc[a, cols].copy(); Xm['SALE1'] = tr.loc[a, 'SALE1'].values
    q = np.zeros(len(a))
    for k, (i, j) in enumerate(GroupKFold(5).split(Xm, ya, tr.loc[a, 'HUELLA'].values)):
        q[j] = np.mean([lgb.train({**P, 'objective': 'binary', 'seed': s}, lgb.Dataset(Xm.iloc[i], ya[i]), 300).predict(Xm.iloc[j])
                        for s in (42, 7)], 0)
        print('  maestro, grupo %d listo  %.0fs' % (k, time.time() - t0), flush=True)
    pd.DataFrame({'q': q}, index=a).to_parquet(fq)
s1 = tr.loc[a, 'SALE1'].values
print('maestro: AUC fuera de grupo %.4f (sale %.4f, queda %.4f); media q %.4f vs T %.4f' % (
    roc_auc_score(ya, q), roc_auc_score(ya[s1 == 1], q[s1 == 1]), roc_auc_score(ya[s1 == 0], q[s1 == 0]), q.mean(), ya.mean()))

# 2) alumnos: mismo LGB prof, etiqueta dura vs suave
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
R = {k: rk(prob(f'oofL_{k}_completo')) for k in W}
G = E.OUT / 'gpu'
full = rk((np.load(G / 'tabicl_ago_completo_sel_ctx0_s7.npy') + np.load(G / 'tabicl_ago_completo_sel_d1_ctx0_s7.npy')) / 2)
m26 = lambda Q: (Q['xgb'] + 2 * Q['cat_todas'] + Q['prof'] + 4 * Q['l127'] + 6 * full) / 14
b = auc3(m26(R)); print('envio26 %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
res = {}
for nombre, alfa in (('dura', 0.0), ('suave50', 0.5), ('suave100', 1.0)):
    f = E.OUT / f'oofL_prof3_{nombre}_completo.parquet'
    if not f.exists():
        yy = alfa * q + (1 - alfa) * ya
        p = np.mean([lgb.train({**P, 'objective': 'cross_entropy', 'seed': s}, lgb.Dataset(tr.loc[a, cols], yy), 300)
                     .predict(tr.loc[ev, cols]) for s in SEM], 0)
        pd.Series(p, index=ev).rename('p').to_frame().to_parquet(f)
    p = prob(f'oofL_prof3_{nombre}_completo'); res[nombre] = auc3(p)
    mz = auc3(m26({**R, 'prof': rk(p)}))
    print('%-9s solo %.5f (h0 %.5f, h1 %.5f) | dif con dura: %s | en la mezcla en lugar de prof: %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        nombre, *res[nombre], '%+.5f (h1 %+.5f)' % (res[nombre][0] - res['dura'][0], res[nombre][2] - res['dura'][2]),
        *(mz - b), time.time() - t0), flush=True)
