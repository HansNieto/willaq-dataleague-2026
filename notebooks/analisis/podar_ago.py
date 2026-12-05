"""¿Qué variables sobran? (vie 4 dic, ~4 pm; pedido del usuario: cuánto aportan los deltas, y si hay originales que ya no
sirven porque están los ratios). Agosto honesto (mayo-julio 'completo' -> agosto), LightGBM 63 hojas, 300 árboles, 5 semillas,
todo con la regla del ingreso. Mismas 95 variables y mismo orden que 'todas' en analisis/bloques_ago.py.
  1. Importancia por permutación en agosto (modelo de 95): cuánto baja el AUC si se baraja una variable (o un grupo), por
     separado en cada mitad de clientes (h0, h1). 2 barajadas, promedio.
  2. Poda: se ordenan las variables SOLO con la mitad h0 y se reentrena sin las k menos útiles. La mitad h1 no se usó para
     elegir: es la prueba honesta.
  3. Hipótesis: sin D2; sin los deltas de las 8 variables con deltas menos útiles (h0); sin los 16 originales que entran
     en algún ratio (features.crear_variables).
Correr desde la raíz, sin CLAVE:  python analisis/podar_ago.py   (guarda experimentos/podar_importancia.csv)"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, LAG_VARS, agregar_d2
from clave import clave_cliente, marca_ingreso
from features import cargar, huella

assert os.environ.get('CLAVE') != 'k2'
t0 = time.time()
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
raw = [c for c in cargar().columns if c not in ('ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'ANTIGUEDAD_PRIMER_DESEM_ENT')]
RAT = [c for c in d.columns if c not in raw + ['ANTIGUEDAD_PRIMER_DESEM_ENT', 'ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'HUELLA', 'MI']]
COMP = ['PEOR_CALIFICACION_RCC_ULT12M', 'SALCAP_TOT_RCC', 'INGRESO', 'SALDO_VIGENTE', 'SALDO_CONSUMO_PROM_RCC_ULT3M', 'MTOUSO_TARJETA_RCC',
        'MONTO_DESEMBOLSADO_ENT', 'MESES_PENDIENTES_MAX', 'PLAZO_PROM_MESES_ENT', 'NRO_DESEMBOLSOS_ENT_ULT60M', 'TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL',
        'SALDO_STDDEV_ENT_ULT6M', 'SALDO_STDDEV_ENT_ULT12M', 'NROENT_DIR_CONSUMO_RCC_3M', 'NROENT_TOT_RCC', 'NROENT_USO_TARJ_RCC']
assert set(COMP) <= set(raw) and len(RAT) == 15
tr = L.tr.copy()
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * a1 + 1 * a2
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, E.SEL + D1COLS, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
SAL = list(salida.NUEVAS)
c95 = raw + RAT + D1COLS + D2COLS + SAL
BLOQUE = {**{v: 'ORIG' for v in raw}, **{v: 'RAT' for v in RAT}, **{v: 'D1' for v in D1COLS}, **{v: 'D2' for v in D2COLS}, **{v: 'SAL' for v in SAL}}
P = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1,
         num_threads=16, num_leaves=63, min_child_samples=100)
SEM = (42, 7, 2026, 1, 99)
entrenar = lambda c: [lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), 300) for s in SEM]
predecir = lambda M, X: np.mean([m.predict(X) for m in M], 0)
fila = lambda nom, s: print('  %-62s %.5f (h0 %.5f, h1 %.5f)' % (nom, *s), flush=True)

M = entrenar(c95); X = tr.loc[ev, c95]
base = auc3(regla(predecir(M, X)))
print('95 variables, con la regla: %.5f (h0 %.5f, h1 %.5f)  (%.0fs)' % (*base, time.time() - t0), flush=True)
PERM = [np.random.default_rng(s).permutation(len(ev)) for s in (0, 1)]


def caida(cols):
    """Caída del AUC con la regla (total, h0, h1) al barajar juntas las columnas cols en agosto; promedio de 2 barajadas."""
    out = []
    for pr in PERM:
        Xp = X.copy()
        for v in cols:
            Xp[v] = X[v].values[pr]
        out.append(base - auc3(regla(predecir(M, Xp))))
    return np.mean(out, 0)


imp = pd.DataFrame({v: caida([v]) for v in c95}, index=['total', 'h0', 'h1']).T
imp['bloque'] = imp.index.map(BLOQUE)
imp.sort_values('h0', ascending=False).to_csv(E.OUT / 'podar_importancia.csv')
print('\n1. importancia por permutación (caída del AUC x 1e4; ordenadas por h0)  (%.0fs)' % (time.time() - t0))
o = imp.sort_values('h0', ascending=False)
for v, r in o.iterrows():
    print('  %-40s %-5s total %6.1f  h0 %6.1f  h1 %6.1f' % (v, r.bloque, 1e4 * r.total, 1e4 * r.h0, 1e4 * r.h1))
print('  correlación entre mitades (h0 vs h1): %.2f' % imp.h0.corr(imp.h1, method='spearman'))
print('\n  grupos:')
G = {**{'deltas de ' + b: ['D1_' + b, 'D2_' + b] for b in LAG_VARS}, **{'bloque ' + k: [v for v in c95 if BLOQUE[v] == k] for k in ('ORIG', 'RAT', 'D1', 'D2', 'SAL')},
     'todos los deltas (D1 + D2)': D1COLS + D2COLS, 'los 16 originales de los ratios': COMP}
gi = pd.DataFrame({g: caida(c) for g, c in G.items()}, index=['total', 'h0', 'h1']).T.sort_values('h0', ascending=False)
for g, r in gi.iterrows():
    print('  %-48s total %6.1f  h0 %6.1f  h1 %6.1f' % (g, 1e4 * r.total, 1e4 * r.h0, 1e4 * r.h1))
gi.to_csv(E.OUT / 'podar_grupos.csv')

print('\n2. poda: sin las k menos útiles según h0 (h1 = prueba honesta)  (%.0fs)' % (time.time() - t0), flush=True)
fila('todas (95)', base)
orden = list(imp.h0.sort_values().index)
for k in (15, 30, 45, 55, 65):
    c = [v for v in c95 if v not in set(orden[:k])]
    p = predecir(entrenar(c), tr.loc[ev, c]); np.save(E.OUT / f'podar_k{len(c)}.npy', p)
    fila('las %d más útiles (quita %d)' % (len(c), k), auc3(regla(p)))
    print('     quitadas: %s' % ', '.join(orden[:k]) if k == 15 else '     + quitadas: %s' % ', '.join(orden[k_prev:k]), flush=True)
    k_prev = k

print('\n3. hipótesis  (%.0fs)' % (time.time() - t0), flush=True)
dg = gi.loc[['deltas de ' + b for b in LAG_VARS]].h0.sort_values()
debiles = [g.replace('deltas de ', '') for g in dg.index[:8]]
H = {'sin D2 (79)': [v for v in c95 if v not in D2COLS],
     'sin los deltas de las 8 más débiles en h0 (79)': [v for v in c95 if v not in ['D1_' + b for b in debiles] + ['D2_' + b for b in debiles]],
     'sin los 16 originales que entran en ratios (79)': [v for v in c95 if v not in COMP]}
print('  deltas más débiles en h0:', ', '.join(debiles))
for nom, c in H.items():
    fila(nom, auc3(regla(predecir(entrenar(c), tr.loc[ev, c]))))
print('%.0fs' % (time.time() - t0))
