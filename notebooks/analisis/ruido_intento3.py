"""¿Qué se puede esperar de un intento 3 parecido a envio33? (vie 4 dic, ~1:30 pm). Correr desde la raíz, sin CLAVE:
  python analisis/ruido_intento3.py
Sobre agosto honesto + regla: la mezcla de producción (análoga a envio33) contra las variantes de árboles con la llave k2
(análoga a envio34) y k2 sin las filas marcadas (k2_sinmarca), si existen los .npz de analisis/clave_ago.py.
En 1000 particiones al azar 30/70 de las filas (como el público y el privado de Kaggle):
  - sd de la diferencia variante − envio33 en el 30%, y la probabilidad de que la variante saque >= +0.00082 sobre envio33
    en el 30% (lo que le falta a envio33 = 0.729179 para llegar a 0.73);
  - en el 70%, la ganancia media de quedarse con el mejor de los dos (Kaggle toma el mejor privado de los finales marcados)."""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
from clave import clave_cliente, marca_ingreso

assert os.environ.get('CLAVE') != 'k2'
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
ev = d.index[d.MI == 3]; y = d.TARGET[ev].astype(int).values
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
g = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
t8 = rk(np.mean([np.load(f) for f in F8], 0)); C = rk(g('cat_todas_fsd2_completo'))
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * a1 + 1 * a2
V = {'envio33 (huella)': regla((rk(g('xgb_fsd2t_completo')) + 2 * C + rk(g('prof_fsd2t_completo')) + 4 * rk(g('l127_fsd2t_completo')) + 6 * t8) / 14)}
for v in ('k2', 'k2_sinmarca'):
    f = E.OUT / f'clave_ago_{v}.npz'
    Q = np.load(f) if f.exists() else None
    if Q is not None and all(k in Q.files for k in ('xgb', 'prof', 'l127')):   # clave_ago.py guarda modelo por modelo
        V['arboles ' + v] = regla((rk(Q['xgb']) + 2 * C + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * t8) / 14)
rng = np.random.default_rng(2026)
n = len(y); B = 1000
pub = {k: np.empty(B) for k in V}; pri = {k: np.empty(B) for k in V}
for i in range(B):
    m = np.zeros(n, bool); m[rng.choice(n, int(0.3 * n), replace=False)] = True
    for k, s in V.items():
        pub[k][i] = roc_auc_score(y[m], s[m]); pri[k][i] = roc_auc_score(y[~m], s[~m])
b = 'envio33 (huella)'
print('agosto completo: ' + ', '.join('%s %.5f' % (k, roc_auc_score(y, s)) for k, s in V.items()))
for k in V:
    if k == b: continue
    dp, dv = pub[k] - pub[b], pri[k] - pri[b]
    print('%s - envio33: 30%% media %+.5f sd %.5f, P(>= +0.00082) %.3f | 70%% media %+.5f sd %.5f | '
          'ganancia media del mejor de los dos en el 70%% %+.5f | spearman %.5f' % (
              k, dp.mean(), dp.std(), (dp >= 0.00082).mean(), dv.mean(), dv.std(), np.maximum(dv, 0).mean(),
              pd.Series(V[k]).corr(pd.Series(V[b]), method='spearman')))
