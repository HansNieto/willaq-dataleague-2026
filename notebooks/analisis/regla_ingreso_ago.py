"""Regla del ingreso actualizado en agosto honesto (vie 4 dic, ~12:45 pm). Correr desde la raíz: python analisis/regla_ingreso_ago.py
Las filas con nivel1 de clave.marca_ingreso (el INGRESO cambió respecto al mes anterior del mismo cliente) se ponen arriba de todo,
conservando su orden; nivel2 (cambió el mes previo) justo debajo. Se mide sobre la mezcla de producción (análoga a envio31: TabICL
con todo el contexto) y sobre la mezcla con los árboles de la llave k2 (experimentos/clave_ago_k2.npz, de analisis/clave_ago.py)."""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
from clave import clave_cliente, marca_ingreso
from features import huella

assert os.environ.get('CLAVE') != 'k2', 'correr sin CLAVE: las mitades usan la huella original'
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
ev = d.index[(d.MI == 3)]; y = d.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
g = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
t8 = rk(np.mean([np.load(f) for f in F8], 0)); C = rk(g('cat_todas_fsd2_completo'))
P = np.load(E.OUT / 'clave_ago_k2.npz')
M = {'produccion (huella)': (rk(g('xgb_fsd2t_completo')) + 2 * C + rk(g('prof_fsd2t_completo')) + 4 * rk(g('l127_fsd2t_completo')) + 6 * t8) / 14,
     'arboles con llave k2': (rk(P['xgb']) + 2 * C + rk(P['prof']) + 4 * rk(P['l127']) + 6 * t8) / 14}
for v in ('huella_sinmarca', 'k2_sinmarca', 'huella_d1x'):   # variantes de analisis/clave_ago.py: sin las filas marcadas (SIN_MARCADAS=1) o con deltas extra (D1X=1)
    if (E.OUT / f'clave_ago_{v}.npz').exists():
        Q = np.load(E.OUT / f'clave_ago_{v}.npz')
        M['arboles ' + v] = (rk(Q['xgb']) + 2 * C + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * t8) / 14
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
print('agosto: nivel1 %d filas (TARGET %.3f), nivel2 %d filas (TARGET %.3f)' % (a1.sum(), y[a1].mean(), a2.sum(), y[a2].mean()))
for nom, s in M.items():
    s = rk(s); b = auc3(s)
    r1 = s + 2 * a1
    r2 = s + 2 * a1 + 1 * a2
    print('%-22s sin regla %.5f (h0 %.5f, h1 %.5f)' % (nom, *b))
    for et, r in (('+ nivel1', r1), ('+ nivel1 + nivel2', r2)):
        x = auc3(r)
        print('   %-18s %.5f (h0 %.5f, h1 %.5f)  dif %+.5f (h0 %+.5f, h1 %+.5f)' % (et, *x, *(x - b)))
    print('   percentil medio de nivel1 sin regla: %.3f' % s[a1].mean())
