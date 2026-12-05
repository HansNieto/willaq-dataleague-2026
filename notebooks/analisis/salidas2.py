"""Seguimiento de analisis/salidas.py: cómo armar julio, y cuánto vale el arreglo en el modelo final.
Julio 'rec' (48763 filas) deja fuera a los que salen de la base en agosto (10204, 60% con TARGET original 1) y a otros
quedados. Variantes de julio (etiqueta = TARGET_LIMPIO si existe, si no el TARGET original de 2 meses):
  A rec                     (actual)
  B rec + salen             (los que no están en agosto, con su TARGET original)
  C B + quedados seguros    (dado0 y dado1_ago0 que siguen en agosto: etiqueta 0 segura)
  D julio completo          (todas las filas; 'ambiguo' = 1)
  E D con 'ambiguo' = 0.85  (etiqueta suave; 85% de los 1 de 2 meses serían de agosto)
Simulación del final: en septiembre, julio es el PENÚLTIMO mes y agosto está completo. Aquí se imita quitando las
salidas de junio (penúltimo mes del fold) y midiendo cuánto se pierde.
Agosto honesto, LGB prof 3 semillas; h0 para mirar, h1 para reportar. Correr desde la raíz: python analisis/salidas2.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; d = E.df; COLS = E.SEL + D1COLS
uni = ~d.duplicated(['HUELLA', 'MI'], keep=False)
pres = {k: set(d.HUELLA[(d.MI == k) & uni]) for k in range(5)}
sig = np.array([hh in pres.get(m + 1, ()) for hh, m in zip(d.HUELLA, d.MI)])
tr['SALE'] = pd.Series(np.where(uni, ~sig, np.nan), index=d.index).reindex(tr.index)
yj = tr.YL.where(tr.YL.notna(), tr.TARGET).astype(float)          # etiqueta de julio: limpia si existe, si no la original
j = tr.MI == 2; o = tr.ORIG
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
mj = tr.index[tr.MI < 2]
JUL = {'A rec': j & (o == 'reconstruido'),
       'B rec + salen': j & ((o == 'reconstruido') | (tr.SALE == 1)),
       'C B + quedados seguros': j & ((o == 'reconstruido') | (tr.SALE == 1) | (o.isin(['dado0', 'dado1_ago0']) & (tr.SALE == 0))),
       'D julio completo': j}
P = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
         bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[h == 0], s[h == 0]), roc_auc_score(yv[h == 1], s[h == 1]))


def fit(a, ya, obj='binary'):
    return np.mean([lgb.train({**P, 'objective': obj, 'seed': s}, lgb.Dataset(tr.loc[a, COLS], np.asarray(ya, float)), 300)
                    .predict(tr.loc[ev, COLS]) for s in (42, 7, 2026)], axis=0)


O = {}
for n, mk in JUL.items():
    a = mj.append(tr.index[mk]); ya = pd.concat([tr.TARGET[mj].astype(float), yj[tr.index[mk]]])
    O[n] = fit(a, ya); print('  %-24s julio %5d filas, tasa julio %.3f' % (n, mk.sum(), yj[mk].mean()), flush=True)
mk = JUL['D julio completo']; ys = yj.copy(); ys[j & (o == 'ambiguo')] = 0.85
O['E D, ambiguo = 0.85'] = fit(mj.append(tr.index[mk]), pd.concat([tr.TARGET[mj].astype(float), ys[tr.index[mk]]]), 'cross_entropy')
print('  E listo', flush=True)

r0 = auc3(O['A rec'])
print('\n%-24s %8s %9s %9s %9s' % ('julio (LGB solo)', 'agosto', 'dif', 'h0', 'h1'))
for n in O:
    r = auc3(O[n]); print('%-24s %.5f %+9.5f %+9.5f %+9.5f' % (n, r[0], r[0] - r0[0], r[1] - r0[1], r[2] - r0[2]))
mejor = max([k for k in O if k != 'A rec'], key=lambda k: auc3(O[k])[1])      # se elige con h0
print('mejor por h0:', mejor)

# simulación del final: junio (penúltimo mes) sin sus salidas, con julio = el mejor
mkb = JUL.get(mejor, JUL['D julio completo']); jb = tr.index[mkb]
yb = ys if mejor.startswith('E') else yj
jun_sin = tr.index[(tr.MI == 1) & (tr.SALE != 1)]; may = tr.index[tr.MI == 0]
sim_c = fit(may.append(tr.index[tr.MI == 1]).append(jb), pd.concat([tr.TARGET[may].astype(float), tr.TARGET[tr.index[tr.MI == 1]].astype(float), yb[jb]]),
            'cross_entropy' if mejor.startswith('E') else 'binary')
sim_h = fit(may.append(jun_sin).append(jb), pd.concat([tr.TARGET[may].astype(float), tr.TARGET[jun_sin].astype(float), yb[jb]]),
            'cross_entropy' if mejor.startswith('E') else 'binary')
rc, rh = auc3(sim_c), auc3(sim_h)
print('\nsimulación del final (julio = %s): junio completo %.5f, junio sin sus salidas %.5f -> el hueco del penúltimo mes cuesta %+.5f (h0 %+.5f, h1 %+.5f)' % (
    mejor, rc[0], rh[0], rc[0] - rh[0], rc[1] - rh[1], rc[2] - rh[2]))

# mezcla de envio23 cambiando solo el prof (los demás componentes siguen con julio 'rec')
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev]
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
resto = rk(prob('oofL_xgb_d1x3_rec')) + 2 * rk(prob('oofL_cat_todas_d1_rec')) + 4 * rk(prob('oofL_lgb127_400_s10_d1_rec')) + 3 * rk(tab)
m0 = auc3((resto + rk(O['A rec'])) / 11)
print('\nmezcla envio23 (prof 3 semillas) %.5f; cambiando solo el prof:' % m0[0])
for n in O:
    if n != 'A rec':
        r = auc3((resto + rk(O[n])) / 11); print('  %-24s %+.5f (h0 %+.5f, h1 %+.5f)' % (n, r[0] - m0[0], r[1] - m0[1], r[2] - m0[2]))
pd.DataFrame({k: v for k, v in O.items()}, index=ev).to_parquet(E.OUT / 'oofL_salidas2.parquet')
