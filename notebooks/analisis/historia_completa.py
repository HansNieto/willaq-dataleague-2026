"""Historia completa del cliente: ¿hay una palanca grande que todavía no usamos? Agosto honesto (mayo-julio rec -> agosto),
eligiendo con la mitad h0 de los clientes y reportando h1.
Motivo: según el Overview, la población son clientes que YA tienen un crédito de consumo vigente en el banco. Cada mes
~16% sale de la población, y los que salen tienen 4 veces más TARGET (renovación o compra de deuda). Eso solo se ve con
el mes siguiente (no existe para septiembre), pero la historia previa del cliente sí existe.
Variantes sobre el LGB prof (63 hojas, 300 árboles, 3 semillas):
  base     : SEL + 16 deltas (D1COLS)
  d1_todas : + deltas de las demás variables numéricas (sin relojes: variables cuya mediana del delta no es 0)
  visto    : + si el cliente estaba en t-1, en t-1 y t-2, o volvió (NaN cuando ese mes no existe en los datos)
  reloj    : + ANTIGUEDAD_PRIMER_DESEM_ENT (antigüedad del primer desembolso en el banco)
  todo     : las tres juntas
Correr desde la raíz del proyecto: python analisis/historia_completa.py
Salida: experimentos/oofL_hc_<variante>_rec.parquet y la tabla en pantalla."""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import LAG_VARS, D1COLS

tr = L.tr; idx, Y = L.filas_julio('rec'); d = E.df
uni = ~d.duplicated(['HUELLA', 'MI'], keep=False)

# deltas de las variables que no están en LAG_VARS
RELOJ = ['ANTIGÜEDAD_SF', 'EDAD', 'ANTIGUEDAD_PRIMER_DESEM_ENT', 'MESES_VIG_CREORI_MIN', 'INGRESO']
cand = [c for c in E.NUMS if c not in LAG_VARS and c not in RELOJ]
prev = d.loc[uni, ['HUELLA', 'MI'] + cand].copy(); prev['MI'] += 1
m = d[['HUELLA', 'MI']].reset_index().merge(prev, on=['HUELLA', 'MI'], how='left').set_index('index').loc[d.index]
X = pd.DataFrame(index=d.index)
fuera = []
for c in cand:
    v = (d[c] - m[c]).where(uni)
    med = v.groupby(d.MI).median().loc[1:4]
    if (med.abs() > 1e-9).any():
        fuera.append('%s (medianas %s)' % (c, ' '.join('%.3g' % x for x in med.values)))
        continue
    X['D1X_' + c] = v
D1X = list(X.columns)
print('deltas nuevos: %d; fuera por parecer reloj: %s' % (len(D1X), fuera or 'ninguna'), flush=True)

# presencia del cliente en meses anteriores
pres = {k: set(d.HUELLA[(d.MI == k) & uni]) for k in range(5)}
en = lambda k: np.array([h in pres.get(mi - k, ()) for h, mi in zip(d.HUELLA, d.MI)])
e1, e2 = en(1), en(2)
X['VISTO1'] = np.where(d.MI >= 1, e1, np.nan)
X['VISTO2'] = np.where(d.MI >= 2, e1 & e2, np.nan)
X['VUELVE'] = np.where(d.MI >= 2, ~e1 & e2, np.nan)
X.loc[~uni, ['VISTO1', 'VISTO2', 'VUELVE']] = np.nan
VIS = ['VISTO1', 'VISTO2', 'VUELVE']
T = tr.join(X)

ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
base = E.SEL + D1COLS
VAR = dict(base=base, d1_todas=base + D1X, visto=base + VIS, reloj=base + ['ANTIGUEDAD_PRIMER_DESEM_ENT'],
           todo=base + D1X + VIS + ['ANTIGUEDAD_PRIMER_DESEM_ENT'])
P = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
         bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[h == 0], s[h == 0]), roc_auc_score(yv[h == 1], s[h == 1]))
O = {}
for n, cols in VAR.items():
    f = E.OUT / f'oofL_hc_{n}_rec.parquet'
    if f.exists():
        O[n] = pd.read_parquet(f).p.values
    else:
        t0 = time.time()
        O[n] = np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(T.loc[a, cols], ya), 300).predict(T.loc[ev, cols])
                        for s in (42, 7, 2026)], axis=0)
        pd.Series(O[n], index=ev).rename('p').to_frame().to_parquet(f)
        print('  %s listo (%d variables, %.0f s)' % (n, len(cols), time.time() - t0), flush=True)
r0 = auc3(O['base'])
print('\n%-10s %8s %8s %8s   (solo, diferencia con base)' % ('variante', 'agosto', 'h0', 'h1'))
for n in VAR:
    r = auc3(O[n]); print('%-10s %.5f %+.5f %+.5f %+.5f' % (n, r[0], r[0] - r0[0], r[1] - r0[1], r[2] - r0[2]))

# en la mezcla de envio23, cambiando el prof de 10 semillas por cada variante (todas con 3 semillas)
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev]
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
resto = rk(prob('oofL_xgb_d1x3_rec')) + 2 * rk(prob('oofL_cat_todas_d1_rec')) + 4 * rk(prob('oofL_lgb127_400_s10_d1_rec')) + 3 * rk(tab)
m0 = auc3((resto + rk(O['base'])) / 11)
print('\nmezcla envio23 con prof = base: %.5f (h0 %.5f, h1 %.5f)' % m0)
for n in VAR:
    if n == 'base':
        continue
    r1 = auc3((resto + rk(O[n])) / 11); r2 = auc3((resto + rk(O['base']) + 2 * rk(O[n])) / 13)
    print('%-10s en vez de prof %+.5f (h0 %+.5f, h1 %+.5f) | sumado peso 2 %+.5f (h0 %+.5f, h1 %+.5f)' % (
        (n,) + tuple(np.subtract(r1, m0)) + tuple(np.subtract(r2, m0))))
