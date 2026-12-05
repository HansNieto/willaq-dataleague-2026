"""Clientes que salen de la base (no están el mes siguiente): ~16% de las filas, con 4 veces más TARGET.
1) Julio 'rec' solo trae clientes que SIGUEN en agosto y septiembre: faltan justo los que salen. Variantes de julio.
2) El positivo mezcla dos mecanismos: sale de la base (compra de deuda / renovación) o se queda con un crédito nuevo.
   Modelo de 4 clases (sale o no x TARGET) y P(TARGET) = P(sale, 1) + P(queda, 1).
Agosto honesto (mayo-julio -> agosto), LGB prof de 3 semillas, h0 para mirar y h1 para reportar.
Correr desde la raíz del proyecto: python analisis/salidas.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; d = E.df; COLS = E.SEL + D1COLS
uni = ~d.duplicated(['HUELLA', 'MI'], keep=False)
pres = {k: set(d.HUELLA[(d.MI == k) & uni]) for k in range(5)}
sig = np.array([h in pres.get(m + 1, ()) for h, m in zip(d.HUELLA, d.MI)])
tr['SALE'] = pd.Series(np.where(uni, ~sig, np.nan), index=d.index).reindex(tr.index)   # NaN si la huella choca

j = tr.MI == 2
print('julio: %d filas; ORIG:' % j.sum(), tr.loc[j, 'ORIG'].value_counts(dropna=False).to_dict())
print('julio por SALE (1 = no está en agosto):')
print(pd.crosstab(tr.loc[j, 'ORIG'].fillna('NA'), tr.loc[j, 'SALE'].fillna(-1), margins=True).to_string())
for m in range(4):
    g = tr[(tr.MI == m) & tr.SALE.notna()]
    print('mes %d: sale %.3f; TARGET si sale %.3f, si queda %.3f' % (m, g.SALE.mean(), g.TARGET[g.SALE == 1].mean(), g.TARGET[g.SALE == 0].mean()))

ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
idx, Y = L.filas_julio('rec')
base = idx[tr.loc[idx, 'MI'].values < 3]
mj = tr.index[(tr.MI < 2)]
jsal = tr.index[j & (tr.SALE == 1)]                                   # julio que sale en agosto
VAR = {'rec (actual)': (base, Y[base]),
       'sin julio': (mj, tr.TARGET[mj]),
       'rec + julio que sale': (base.append(jsal), pd.concat([Y[base], tr.TARGET[jsal]]))}
P = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
         bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[h == 0], s[h == 0]), roc_auc_score(yv[h == 1], s[h == 1]))
O = {}
for n, (a, ya) in VAR.items():
    O[n] = np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, COLS], ya.astype(int).values), 300).predict(tr.loc[ev, COLS])
                    for s in (42, 7, 2026)], axis=0)
    print('  %-28s filas %d, tasa %.3f' % (n, len(a), ya.mean()), flush=True)

# 4 clases: SALE x TARGET (filas con SALE conocido); julio = rec + julio que sale
for n, (a, ya) in (('4 clases, rec + sale', VAR['rec + julio que sale']), ('4 clases, sin julio', VAR['sin julio'])):
    a = a[tr.loc[a, 'SALE'].notna().values]; ya = ya[a]
    c = (2 * tr.loc[a, 'SALE'].values + ya.astype(int).values).astype(int)
    PM = {**P, 'objective': 'multiclass', 'num_class': 4}
    pr = np.mean([lgb.train({**PM, 'seed': s}, lgb.Dataset(tr.loc[a, COLS], c), 300).predict(tr.loc[ev, COLS]) for s in (42, 7, 2026)], axis=0)
    O[n] = pr[:, 1] + pr[:, 3]
    print('  %-28s clases %s' % (n, np.bincount(c).tolist()), flush=True)

r0 = auc3(O['rec (actual)'])
print('\n%-28s %8s %9s %9s %9s' % ('variante (solo)', 'agosto', 'dif', 'h0', 'h1'))
for n in O:
    r = auc3(O[n]); print('%-28s %.5f %+9.5f %+9.5f %+9.5f' % (n, r[0], r[0] - r0[0], r[1] - r0[1], r[2] - r0[2]))
for n, p in O.items():
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f"oofL_sal_{n.split(',')[0].replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'mas')}.parquet")
