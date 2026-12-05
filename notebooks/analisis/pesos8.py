"""envio18 + TabICL por cliente (analisis/tabicl_cliente.py) en agosto honesto: cuánto suma con 1, 2 o 3 semillas
y con qué peso. Usa las semillas que ya tengan oofL_tabicl_cli_s<semilla>_rec.parquet.
Correr desde la raíz del proyecto: python analisis/pesos8.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
sp = lambda a, b: pd.Series(np.asarray(a)).corr(pd.Series(np.asarray(b)), method='spearman')
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))

tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
C = dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
         l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), l511=rk(prob('oofL_memo_l511_m40_250_d1_rec')), tab=rk(tab))
semillas = [s for s in (42, 7, 2026) if (E.OUT / f'oofL_tabicl_cli_s{s}_rec.parquet').exists()]
cli = {s: prob(f'oofL_tabicl_cli_s{s}_rec') for s in semillas}
for s in semillas:
    print('TabICL por cliente semilla %d solo: %.4f | spearman con el TabICL actual %.3f' % (s, roc_auc_score(yv, cli[s]), sp(cli[s], tab)))
grupos = {'semilla 42': [42]}
if len(semillas) > 1:
    grupos['%d semillas %s' % (len(semillas), semillas)] = semillas
    print('spearman entre semillas 42 y %d: %.3f' % (semillas[1], sp(cli[42], cli[semillas[1]])))
for n, ss in grupos.items():
    p = sum(cli[s] for s in ss) / len(ss); C[n] = rk(p)
    print('TabICL por cliente, %s, solo: %.4f' % (n, roc_auc_score(yv, p)))

mez = lambda w: sum(v * C[k] for k, v in w.items() if v) / sum(w.values())
W18 = dict(xgb=1, cat=2, prof=1, l127=2, l511=2, tab=3)
ref = auc3(mez(W18)); print('\nenvio18 %.4f (h0 %.4f h1 %.4f)' % ref)
for n in grupos:
    for w in (1, 1.5, 2, 3):
        r = auc3(mez({**W18, n: w}))
        print('+ %-22s peso %-4s %.5f  %+.5f (h0 %+.5f h1 %+.5f)' % (n, w, r[0], r[0] - ref[0], r[1] - ref[1], r[2] - ref[2]))
    r = auc3(mez({**W18, 'tab': 2, n: 2}))
    print('+ %-22s peso 2 y TabICL actual 2: %.5f  %+.5f (h0 %+.5f h1 %+.5f)' % (n, r[0], r[0] - ref[0], r[1] - ref[1], r[2] - ref[2]))
