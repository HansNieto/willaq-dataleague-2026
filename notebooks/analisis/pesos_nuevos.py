"""Pesos de la mezcla dentro de los 'nuevos de verdad' (vie 4 dic, ~1:23 pm). Correr desde la raíz, sin CLAVE:
  python analisis/pesos_nuevos.py
Dentro de los nuevos de verdad (sin enlace ni con la llave de clave.py; 15% de agosto) la mezcla + regla tiene AUC 0.698, contra
0.734 en los enlazados (analisis/nuevos_tras_regla.py). Se mide cada componente dentro de cada segmento y se prueba usar otros
pesos solo para los nuevos (el resto con los de producción), sobre agosto honesto + regla, por mitades."""
import sys, os, glob, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
from clave import clave_cliente, marca_ingreso
from features import huella

d = E.df
K = clave_cliente(d, d.HUELLA)
n1, n2 = marca_ingreso(d, K)
t = pd.DataFrame({'k': K.values, 'mi': d.MI.values}, index=d.index)
u = ~t.duplicated(['k', 'mi'], keep=False)
b = t[u].copy(); b['mi'] += 1; b['e'] = True
ek = t.reset_index().merge(b, on=['k', 'mi'], how='left').set_index('index').loc[d.index].e.fillna(False).astype(bool) & u
ev = d.index[d.MI == 3]; y = d.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
g = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
R = {'xgb': rk(g('xgb_fsd2t_completo')), 'cat': rk(g('cat_todas_fsd2_completo')), 'prof': rk(g('prof_fsd2t_completo')),
     'l127': rk(g('l127_fsd2t_completo')), 'tab': rk(np.mean([np.load(f) for f in F8], 0))}
W0 = dict(xgb=1, cat=2, prof=1, l127=4, tab=6)
mz = lambda W: sum(W[k] * R[k] for k in W) / sum(W.values())
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda x: x + 2 * a1 + 1 * a2
nv = (~ek.loc[ev].values) & ~a1 & ~a2
en = ek.loc[ev].values & ~a1 & ~a2
base = mz(W0); b0 = auc3(regla(base))
print('mezcla + regla: %.5f (h0 %.5f, h1 %.5f)' % tuple(b0))
for nom, m in (('nuevos de verdad', nv), ('enlazados', en)):
    print('%s (%d filas): ' % (nom, m.sum()) + ', '.join('%s %.4f' % (k, roc_auc_score(y[m], R[k][m])) for k in R)
          + ', mezcla %.4f' % roc_auc_score(y[m], base[m]))
res = []
for w in itertools.product((0, 1, 2), (0, 2, 4), (0, 1, 2), (0, 2, 4), (2, 6, 10)):
    W = dict(zip(R, w))
    if sum(w) == 0: continue
    s = np.where(nv, mz(W), base)
    res.append((*w, *(auc3(regla(s)) - b0)))
T = pd.DataFrame(res, columns=list(R) + ['dif', 'h0', 'h1']).sort_values('dif', ascending=False)
print('\npesos solo para los nuevos (los enlazados quedan con 1/2/1/4/6), mejores 12:')
print(T.head(12).to_string(index=False, float_format=lambda v: '%+.5f' % v))
