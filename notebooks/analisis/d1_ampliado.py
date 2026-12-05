import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS
d = L.DF.copy()
un = ~d.duplicated(['HUELLA','MI'], keep=False)
EXTRA = ['SALDO_STDDEV_ENT_ULT6M','SALDO_STDDEV_ENT_ULT12M','SALDO_COEF_VAR_ENT_ULT6M','SALDO_COEF_VAR_ENT_ULT12M',
         'AVANCE_MONTO_MAX','AVANCE_CUO_TOT','MESES_PENDIENTES_MAX','SALDO_CONVENIO_PROM_RCC_ULT12M','NRO_MESES_ACTIVO_ENT_ULT60M',
         'SALDO_CMAC_ENTRE_SALDOTOT','SALDO_CMAC_ENTRE_SALDOTOT_3M','DEUDA_INGRESO','CONSUMO_INGRESO','SALDO_FUERA_ENT','DEUDA_FUERA_PROP','CALIF_ORD']
PCT = ['SALCAP_TOT_RCC','SALDO_CONSUMO_PROM_RCC_ULT3M','MTOUSO_TARJETA_RCC','SALDO_VIGENTE','SALDO_FUERA_ENT']
prev = d.loc[un, ['HUELLA','MI'] + list(dict.fromkeys(EXTRA + PCT))].copy(); prev['MI'] += 1
m = d[['HUELLA','MI']].reset_index().merge(prev, on=['HUELLA','MI'], how='left', suffixes=('','_p')).set_index('index').loc[d.index]
for c in EXTRA: d[f'D1_{c}'] = (d[c] - m[c]).where(un)
for c in PCT: d[f'P1_{c}'] = ((d[c] - m[c]) / (m[c].abs() + 1)).where(un)
tr = d.loc[L.tr.index]; idx, y = L.filas_julio('rec')
a = idx[tr.loc[idx,'MI'].values < 3]; ev = tr.index[tr.MI==3]; yv = tr.TARGET[ev].astype(int).values
PX = {**E.p_xgb_optuna(), 'objective':'binary:logistic','tree_method':'hist','max_cat_to_onehot':1,'nthread':16,'verbosity':0}
PL = {'objective':'binary','verbose':-1,'num_threads':16, **E.p_lgb_optuna()}
D1A = [c for c in D1COLS if c not in ('D1_MONTO_DESEMBOLSADO_ENT','D1_INGRESO')]
conj = {'D1 actual (envio13)': E.SEL + D1COLS,
        'D1 actual sin ceros': E.SEL + D1A,
        'D1 ampliado': E.SEL + D1A + [f'D1_{c}' for c in EXTRA],
        'D1 ampliado + pct': E.SEL + D1A + [f'D1_{c}' for c in EXTRA] + [f'P1_{c}' for c in PCT]}
for nm, cols in conj.items():
    px = [xgb.train({**PX,'seed':s}, xgb.DMatrix(tr.loc[a,cols], y[a].astype(int), enable_categorical=True), 380).predict(xgb.DMatrix(tr.loc[ev,cols], enable_categorical=True)) for s in (42,7,2026,11)]
    pl = [lgb.train({**PL,'seed':s}, lgb.Dataset(tr.loc[a,cols], y[a].astype(int)), 280).predict(tr.loc[ev,cols]) for s in (42,7,2026,11)]
    print('%-22s XGB %.4f (%s) | LGB %.4f (%s)' % (nm, roc_auc_score(yv, np.mean(px,0)), ' '.join('%.4f' % roc_auc_score(yv,p) for p in px),
          roc_auc_score(yv, np.mean(pl,0)), ' '.join('%.4f' % roc_auc_score(yv,p) for p in pl)), flush=True)
