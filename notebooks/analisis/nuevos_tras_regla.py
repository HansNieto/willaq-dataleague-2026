"""¿Quedan mal calibrados los 'nuevos' después de la regla del ingreso? (vie 4 dic, ~1:20 pm). Correr desde la raíz, sin CLAVE:
  python analisis/nuevos_tras_regla.py
Los modelos aprendieron 'nuevo' (sin historia por huella) con las filas del INGRESO que cambia adentro (TARGET ~0.9). La regla
saca a esas filas arriba de todo, así que el resto de los 'nuevos' podría quedar sobrevalorado. Se prueba, sobre la mezcla de
producción de agosto + regla (análoga a envio33), correr cada segmento un desplazamiento delta en su percentil, antes de la regla:
  nuevos de verdad (sin enlace ni con la llave de clave.py) y nuevos solo por huella (la llave sí los enlaza)."""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
from clave import clave_cliente, marca_ingreso
from features import huella

assert os.environ.get('CLAVE') != 'k2'
d = E.df
K = clave_cliente(d, d.HUELLA)
n1, n2 = marca_ingreso(d, K)


def presente_antes(llave):
    t = pd.DataFrame({'k': np.asarray(llave), 'mi': d.MI.values}, index=d.index)
    u = ~t.duplicated(['k', 'mi'], keep=False)
    b = t[u].copy(); b['mi'] += 1; b['e'] = True
    m = t.reset_index().merge(b, on=['k', 'mi'], how='left').set_index('index').loc[d.index]
    return m.e.fillna(False).astype(bool) & u


eh, ek = presente_antes(d.HUELLA), presente_antes(K)
ev = d.index[d.MI == 3]; y = d.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
g = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
t8 = rk(np.mean([np.load(f) for f in F8], 0))
s = rk((rk(g('xgb_fsd2t_completo')) + 2 * rk(g('cat_todas_fsd2_completo')) + rk(g('prof_fsd2t_completo'))
        + 4 * rk(g('l127_fsd2t_completo')) + 6 * t8) / 14)
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda x: x + 2 * a1 + 1 * a2
b = auc3(regla(s))
print('agosto, mezcla + regla: %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
seg = {'nuevos de verdad': (~ek.loc[ev].values) & ~a1 & ~a2,
       'nuevos solo por huella': (~eh.loc[ev].values) & ek.loc[ev].values & ~a1 & ~a2,
       'enlazados': eh.loc[ev].values & ~a1 & ~a2}
for nom, m in seg.items():
    print('\n%s: %d filas, TARGET %.3f, percentil medio %.3f, AUC dentro %.4f' % (nom, m.sum(), y[m].mean(), s[m].mean(), roc_auc_score(y[m], s[m])))
    for dl in (-0.08, -0.04, -0.02, -0.01, 0.01, 0.02, 0.04):
        x = auc3(regla(np.clip(s + dl * m, 0, 1)))
        print('   delta %+.2f: %.5f  dif %+.5f (h0 %+.5f, h1 %+.5f)' % (dl, x[0], *(x - b)))
