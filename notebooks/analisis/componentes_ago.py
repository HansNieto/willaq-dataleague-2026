"""AUC de cada componente de envio24 y envio26 en el agosto honesto (entrena mayo-julio, evalúa agosto; julio 'completo'
para los árboles), en total y en las dos mitades de clientes (h0, h1), más las dos mezclas.
Correr desde la raíz del proyecto: python analisis/componentes_ago.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda p: (roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1]))
G = E.OUT / 'gpu'
C = {'XGBoost Optuna + deltas': prob('oofL_xgb_completo'),
     'CatBoost ajustado, 77 variables': prob('oofL_cat_todas_completo'),
     'LightGBM 63 hojas (10 semillas)': prob('oofL_prof_completo'),
     'LightGBM 127 hojas (10 semillas)': prob('oofL_l127_completo'),
     'TabICL de envio24 (20k-40k filas)': (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec')
                                           + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4,
     'TabICL contexto completo (GPU)': (np.load(G / 'tabicl_ago_completo_sel_ctx0_s7.npy')
                                        + np.load(G / 'tabicl_ago_completo_sel_d1_ctx0_s7.npy')) / 2}
for n, p in C.items():
    print('%-36s %.5f  (h0 %.5f, h1 %.5f)' % (n, *auc3(p)))
R = {n: rk(p) for n, p in C.items()}
arb = R['XGBoost Optuna + deltas'] + 2 * R['CatBoost ajustado, 77 variables'] + R['LightGBM 63 hojas (10 semillas)'] + 4 * R['LightGBM 127 hojas (10 semillas)']
print('%-36s %.5f  (h0 %.5f, h1 %.5f)' % ('MEZCLA envio24', *auc3((arb + 3 * R['TabICL de envio24 (20k-40k filas)']) / 11)))
print('%-36s %.5f  (h0 %.5f, h1 %.5f)' % ('MEZCLA envio26', *auc3((arb + 6 * R['TabICL contexto completo (GPU)']) / 14)))
