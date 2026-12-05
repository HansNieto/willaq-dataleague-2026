"""La mezcla de producción (envio33) con los árboles de 65 variables (vie 4 dic, ~4:15 pm; sigue a analisis/reducido_ago.py).
Agosto honesto con la regla. Pesos de envio33: xgb 1, CatBoost 2 (95 variables), prof 1, l127 4, TabICL 6 (las 8 corridas de
experimentos/gpu, como analisis/simple_ago.py). Correr desde la raíz, sin CLAVE:  python analisis/reducido_mezcla_ago.py"""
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
tr = L.tr
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * a1 + 1 * a2
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
TAB, CAT = rk(np.mean([np.load(f) for f in F8], 0)), g('cat_todas_fsd2_completo')
mz = lambda s: (g(f'xgb_{s}') + 2 * CAT + g(f'prof_{s}') + 4 * g(f'l127_{s}') + 6 * TAB) / 14
r95, r65 = auc3(regla(mz('fsd2t_completo'))), auc3(regla(mz('red65_completo')))
print('envio33 (árboles de 95):  %.5f (h0 %.5f, h1 %.5f)' % tuple(r95))
print('árboles de 65:            %.5f (h0 %.5f, h1 %.5f)  dif %+.5f (h0 %+.5f, h1 %+.5f)' % (*r65, *(r65 - r95)))
print('spearman entre las dos: %.5f' % pd.Series(regla(mz('fsd2t_completo'))).corr(pd.Series(regla(mz('red65_completo'))), method='spearman'))
# referencias para reducido_sep.py: spearman de cada envío de 65 variables contra envio33, en agosto
e33 = regla(mz('fsd2t_completo'))
for nom, s in (('envio39 (mezcla de envio33 con árboles de 65)', mz('red65_completo')),
               ('envio40 (4 árboles por igual, 65 + CatBoost de 95)', g('xgb_red65_completo') + g('prof_red65_completo') + g('l127_red65_completo') + CAT),
               ('envio41 (un LightGBM de 65)', g('prof_red65_completo'))):
    print('%-52s AUC %.5f | spearman con envio33 %.5f' % (nom, auc3(regla(s))[0], pd.Series(regla(s)).corr(pd.Series(e33), method='spearman')))
