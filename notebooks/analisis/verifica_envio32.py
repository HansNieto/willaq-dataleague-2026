"""¿Se comporta septiembre como agosto al pasar de envio30 a envio32 (LGB y XGB con las 22 variables de fuera de SEL)?
1) Spearman entre las dos mezclas en agosto honesto (oofL_*_fsd2 vs oofL_*_fsd2t, TabICL de 8 corridas) y en septiembre
   (envio30 vs envio32, mismos TabICL de 200k), y lo mismo por árbol.
2) Deriva de las 22 variables: KS entre julio y agosto contra KS entre agosto y septiembre.
Correr desde la raíz del proyecto: python analisis/verifica_envio32.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
sp = lambda x, y: pd.Series(np.asarray(x)).corr(pd.Series(np.asarray(y)), method='spearman')
ago = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
sep = lambda n: pd.read_parquet(E.OUT / f'testL_completo_{n}.parquet').p.values
PROD = {'xgb': 'xgb_optuna_d1', 'prof': 'lgb_prof_d1', 'l127': 'lgb127_d1'}
print('%-6s spearman sin/con 22 vars:  agosto   septiembre' % 'árbol')
for k, s in PROD.items():
    print('%-6s                           %.4f   %.4f' % (k, sp(ago(f'{k}_fsd2_completo'), ago(f'{k}_fsd2t_completo')),
                                                       sp(sep(f'{s}_fsd2_s10'), sep(f'{s}_fsd2t_s10'))))
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
m30 = (sum(w * rk(ago(f'{k}_fsd2_completo')) for k, w in W.items()) + 6 * t8) / 14
m32 = (sum(w * rk(ago(f'{k}_fsd2{"" if k == "cat_todas" else "t"}_completo')) for k, w in W.items()) + 6 * t8) / 14
e30, e32 = pd.read_csv('envios/envio30_deltas_2meses.csv'), pd.read_csv('envios/envio32_22variables.csv')
pl = pd.read_csv('datos/plantilla_envio.csv')
assert (e30.ID_REGISTRO.values == e32.ID_REGISTRO.values).all() and list(e32.columns) == list(pl.columns)
assert set(e32.ID_REGISTRO) == set(pl.ID_REGISTRO) and len(e32) == len(pl)
print('mezcla: spearman envio30 vs envio32 en agosto %.5f | en septiembre %.5f' % (sp(m30, m32), sp(e30.iloc[:, 1], e32.iloc[:, 1])))
print('septiembre envio32: filas %d, nulos %d, rango [%.4f, %.4f]' % (len(e32), e32.isna().sum().sum(), e32.iloc[:, 1].min(), e32.iloc[:, 1].max()))

EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
te = L.DF[L.DF.SET == 'test']
ks = lambda a, b: ks_2samp(pd.to_numeric(a, errors='coerce').dropna(), pd.to_numeric(b, errors='coerce').dropna()).statistic
print('\n%-32s KS jul-ago  KS ago-sep' % 'variable')
for c in EXTRA:
    print('%-32s %.4f      %.4f' % (c, ks(tr.loc[tr.MI == 2, c], tr.loc[ev, c]), ks(tr.loc[ev, c], te[c])))
