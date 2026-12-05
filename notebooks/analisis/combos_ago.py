"""¿Suman 2 árboles, o un árbol + EBM? (vie 4 dic, ~5:20 pm; el usuario pregunta antes del último envío). Agosto honesto con la
regla. Para cada pareja con el LightGBM de 65 (envio41), el peso del segundo modelo se elige con la mitad h0 y se reporta h1
(honesto). Solo predicciones ya guardadas, no entrena nada. Correr desde la raíz, sin CLAVE:  python analisis/combos_ago.py"""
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
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
b1, b2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * b1 + 1 * b2
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
z = np.load(E.OUT / 'ebm2_ago.npz')
assert (z['y_ev'] == y).all() and np.allclose(z['n1'], b1) and np.allclose(z['n2'], b2), 'EBM no alineado con agosto'
M = {'LightGBM 63 (envio41)': g('prof_red65_completo'), 'XGBoost': g('xgb_red65_completo'), 'LightGBM 127': g('l127_red65_completo'),
     'CatBoost (95 var.)': g('cat_todas_fsd2_completo'), 'EBM (caja blanca)': rk(np.load(E.OUT / 'ebm2_ago_k65_i50_pred.npy')),
     'TabICL': rk(np.mean([np.load(f) for f in F8], 0))}
LGB = M['LightGBM 63 (envio41)']
base = auc3(regla(LGB))
print('%-44s %-8s %s' % ('modelo', 'peso 2.º', 'con regla: total (h0, h1) | h1 contra LightGBM solo'))
for k, p in M.items():
    r = auc3(regla(p))
    print('%-44s %-8s %.5f (h0 %.5f, h1 %.5f) | %+.5f' % (k + ' solo', '', *r, r[2] - base[2]))
print('spearman de cada modelo con el LightGBM (en agosto): ' + ', '.join('%s %.3f' % (k.split(' (')[0], pd.Series(p).corr(pd.Series(LGB), method='spearman'))
                                                              for k, p in M.items() if p is not LGB))
for k, p in M.items():
    if p is LGB:
        continue
    res = {w: auc3(regla((1 - w) * LGB + w * p)) for w in np.round(np.arange(0.1, 0.91, 0.05), 2)}
    w = max(res, key=lambda q: res[q][1])
    print('%-44s %-8.2f %.5f (h0 %.5f, h1 %.5f) | %+.5f' % ('LightGBM + ' + k, w, *res[w], res[w][2] - base[2]))
r4 = auc3(regla(sum(M[k] for k in ('LightGBM 63 (envio41)', 'XGBoost', 'LightGBM 127', 'CatBoost (95 var.)')) / 4))
print('%-44s %-8s %.5f (h0 %.5f, h1 %.5f) | %+.5f' % ('4 árboles por igual (envio40)', '', *r4, r4[2] - base[2]))
for nom, extra in (('EBM', 'EBM (caja blanca)'), ('XGBoost', 'XGBoost')):
    res = {}
    for we in (0.1, 0.15, 0.2, 0.25, 0.3):
        res[we] = auc3(regla((0.65 - we) * LGB + 0.35 * M['TabICL'] + we * M[extra]))   # el peso extra sale del LightGBM
    we = max(res, key=lambda q: res[q][1])
    print('%-44s %-8.2f %.5f (h0 %.5f, h1 %.5f) | %+.5f' % ('LightGBM + TabICL 0.35 + ' + nom, we, *res[we], res[we][2] - base[2]))
