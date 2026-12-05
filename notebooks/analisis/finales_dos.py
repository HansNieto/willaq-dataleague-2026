"""¿Tercer final: envio39 o envio42? (vie 4 dic, ~5:10 pm). envio42 = LightGBM 65 + TabICL (2 modelos, dos_modelos.py), envio39 =
mezcla de envio33 con árboles de 65. Agosto con la regla, 1000 particiones 30/70 (el privado es el 70%): cuánto gana el mejor de
{envio33, X} sobre envio33 solo, en agosto completo y solo en h1 (la mitad que no se usó para elegir nada).
Correr desde la raíz, sin CLAVE:  python analisis/finales_dos.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from clave import clave_cliente, marca_ingreso
from features import huella

assert os.environ.get('CLAVE') != 'k2'
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
tr = L.tr
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
b1, b2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * b1 + 1 * b2
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
TAB, CAT, LGB = rk(np.mean([np.load(f) for f in F8], 0)), g('cat_todas_fsd2_completo'), g('prof_red65_completo')
mz = lambda s: (g(f'xgb_{s}') + 2 * CAT + g(f'prof_{s}') + 4 * g(f'l127_{s}') + 6 * TAB) / 14
P = {'e33': regla(mz('fsd2t_completo')), 'e39': regla(mz('red65_completo')), 'e42': regla(0.65 * LGB + 0.35 * TAB)}
print('spearman e39-e42 %.5f, e33-e39 %.5f, e33-e42 %.5f' % tuple(
    pd.Series(P[a]).corr(pd.Series(P[b]), method='spearman') for a, b in (('e39', 'e42'), ('e33', 'e39'), ('e33', 'e42'))))
rng = np.random.default_rng(0)
for nombre, m in (('agosto completo', np.ones(len(y), bool)), ('solo h1', h == 1)):
    ix = np.where(m)[0]; D = []
    for _ in range(1000):
        j = ix[rng.random(len(ix)) < 0.7]
        a = {k: roc_auc_score(y[j], p[j]) for k, p in P.items()}
        D.append((a['e39'] - a['e33'], a['e42'] - a['e33'], max(a['e33'], a['e39']) - a['e33'], max(a['e33'], a['e42']) - a['e33'],
                  max(a.values()) - a['e33']))
    D = np.array(D)
    print('%s: e39-e33 %+.5f (P>0 %.2f) | e42-e33 %+.5f (P>0 %.2f) | mejor de {e33,e39} %+.5f | {e33,e42} %+.5f | {e33,e39,e42} %+.5f' % (
        nombre, D[:, 0].mean(), (D[:, 0] > 0).mean(), D[:, 1].mean(), (D[:, 1] > 0).mean(), D[:, 2].mean(), D[:, 3].mean(), D[:, 4].mean()),
        flush=True)
