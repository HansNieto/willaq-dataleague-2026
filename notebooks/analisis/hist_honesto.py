"""Variables de historia del cliente (sin TARGET) evaluadas en el fold honesto de agosto (julio limpio)."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
d = E.df.copy()
unica = ~d.duplicated(['HUELLA','MI'], keep=False)
LV = E.LAG_VARS + ['PROM_INC_RCC_ULT60M','MONTO_DESEMBOLSADO_ENT','NRO_DESEMBOLSOS_ENT_ULT60M','MESES_VIG_CREORI_MIN','NRO_CUO_PAG_MIN','INGRESO']
base = d.loc[unica, ['HUELLA','MI'] + LV]
for k in (1,2):
    pv = base.copy(); pv['MI'] += k
    pv = pv.rename(columns={c: f'L{k}_{c}' for c in LV})
    d = d.reset_index().merge(pv, on=['HUELLA','MI'], how='left').set_index('index')
    d.loc[~unica[d.index].values, [f'L{k}_{c}' for c in LV]] = np.nan
for c in LV:
    d[f'D1_{c}'] = d[c] - d[f'L1_{c}']; d[f'D2_{c}'] = d[f'L1_{c}'] - d[f'L2_{c}']
d['VISTO_ANTES'] = d['L1_SALCAP_TOT_RCC'].notna().astype(int)
d['N_PREV'] = d.groupby('HUELLA').MI.rank(method='first') - 1
d.loc[~unica[d.index].values, 'N_PREV'] = np.nan
d = d.loc[E.df.index]
idx, y = L.filas_julio('rec')
tr = d.loc[L.tr.index]
PX = {**E.p_xgb_optuna(), 'objective':'binary:logistic','tree_method':'hist','max_cat_to_onehot':1,'nthread':16,'verbosity':0}
conj = {'base': E.SEL,
        'D1 todas': E.SEL + [f'D1_{c}' for c in LV],
        'D1 solo RCC': E.SEL + [f'D1_{c}' for c in E.LAG_VARS + ['PROM_INC_RCC_ULT60M']],
        'D1+D2': E.SEL + [f'D1_{c}' for c in LV] + [f'D2_{c}' for c in LV]}
for var in ('rec', 'sin_julio'):
    idx, y = L.filas_julio(var)
    for fold, mval in (('ago',3),):
        a = idx[tr.loc[idx,'MI'].values < mval]; ev = tr.index[tr.MI==mval]; yv = tr.TARGET[ev].astype(int)
        for nm, cols in conj.items():
            r = []
            for s_ in (42, 7, 2026, 11):
                m = xgb.train({**PX,'seed':s_}, xgb.DMatrix(tr.loc[a,cols], y[a].astype(int), enable_categorical=True), 380)
                r.append(m.predict(xgb.DMatrix(tr.loc[ev,cols], enable_categorical=True)))
            print('%-9s %s %-12s %.4f  (semillas: %s)' % (var, fold, nm, roc_auc_score(yv, np.mean(r,0)), ' '.join('%.4f' % roc_auc_score(yv, q) for q in r)), flush=True)
