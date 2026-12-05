"""¿Se comporta septiembre como agosto al pasar de envio29 a envio30 (árboles con deltas a 2 meses)? Compara el spearman entre
las dos mezclas en agosto honesto (oofL_*_fs vs oofL_*_fsd2, TabICL de 8 corridas) con el de septiembre (envio29s vs envio30,
mismos TabICL de 200k), y lo mismo por árbol. Si en septiembre los cambios son del mismo tamaño que en agosto, la mejora de
agosto (+0.00027) debería trasladarse. Correr desde la raíz del proyecto: python analisis/verifica_envio30.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
sp = lambda x, y: pd.Series(np.asarray(x)).corr(pd.Series(np.asarray(y)), method='spearman')
ago = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
sep = lambda n: pd.read_parquet(E.OUT / f'testL_completo_{n}.parquet').p.values
PROD = {'xgb': ('xgb', 'xgb_optuna_d1'), 'cat_todas': ('cat_todas', 'cat_todas_d1'), 'prof': ('prof', 'lgb_prof_d1'), 'l127': ('l127', 'lgb127_d1')}
print('%-9s  spearman con/sin D2:  agosto   septiembre' % 'árbol')
for k, (a, s) in PROD.items():
    print('%-9s                       %.4f   %.4f' % (k, sp(ago(f'{a}_fs_completo'), ago(f'{a}_fsd2_completo')),
                                                    sp(sep(f'{s}_fs_s10'), sep(f'{s}_fsd2_s10'))))
W = dict(xgb=1, cat_todas=2, prof=1, l127=4)
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
m29a = (sum(w * rk(ago(f'{PROD[k][0]}_fs_completo')) for k, w in W.items()) + 6 * t8) / 14
m30a = (sum(w * rk(ago(f'{PROD[k][0]}_fsd2_completo')) for k, w in W.items()) + 6 * t8) / 14
e29s, e30 = pd.read_csv('envios/envio29s_10semillas.csv'), pd.read_csv('envios/envio30_deltas_2meses.csv')
assert (e29s.ID_REGISTRO.values == e30.ID_REGISTRO.values).all()
print('mezcla: spearman envio29 vs envio30 en agosto %.5f | en septiembre %.5f' % (sp(m29a, m30a), sp(e29s.iloc[:, 1], e30.iloc[:, 1])))
e29 = pd.read_csv('envios/envio29_variables_salida.csv')
print('septiembre: envio30 vs envio29 (subible) %.5f | filas %d, nulos %d, rango [%.4f, %.4f]' % (
    sp(e29.iloc[:, 1], e30.iloc[:, 1]), len(e30), e30.isna().sum().sum(), e30.iloc[:, 1].min(), e30.iloc[:, 1].max()))
