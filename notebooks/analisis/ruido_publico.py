"""Ruido del público de Kaggle (30% del test, al azar) en la DIFERENCIA de AUC entre dos recetas, simulado con agosto
honesto (68.5k filas, casi lo mismo que septiembre). Se sortean muchas particiones 30/70 de agosto y se mide cuánto varía
la diferencia contra envio17 en el 30% (público) y en el 70% (privado). Sirve para saber qué envío informa algo.
Correr desde la raíz del proyecto: python analisis/ruido_publico.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import rankdata
import exp_limpio as L, experimentos as E

tr = L.tr
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
ev = tr.index[tr.MI == 3]; prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
y = tr.TARGET[ev].astype(int).values
C = dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
         l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), l511=rk(prob('oofL_memo_l511_m40_250_d1_rec')), tab=rk(tab))
REC = {'envio17': dict(xgb=1, cat=2, prof=1, l127=4, tab=3),
       'envio18 (l127 2 + l511 2)': dict(xgb=1, cat=2, prof=1, l127=2, l511=2, tab=3),
       'envio20 (A)': dict(xgb=1, cat=2, prof=2, l127=1, l511=2, tab=4),
       'envio21 (E)': dict(xgb=2, cat=2, l511=1, tab=2),
       'sin memorizadores': dict(xgb=1, cat=2, prof=1, tab=3),
       'más memoria (l127 6 + l511 2)': dict(xgb=1, cat=2, prof=1, l127=6, l511=2, tab=3),
       'solo memorizadores': dict(prof=1, l127=4, l511=2)}
S = {n: sum(v * C[k] for k, v in w.items()) / sum(w.values()) for n, w in REC.items()}


def auc(yv, s):
    r = rankdata(s); n1 = yv.sum(); n0 = len(yv) - n1
    return (r[yv == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(0); pub = {n: [] for n in S}; pri = {n: [] for n in S}
for b in range(B):
    m = rng.random(len(y)) < 0.3
    for n, s in S.items():
        pub[n].append(auc(y[m], s[m])); pri[n].append(auc(y[~m], s[~m]))
pub = {n: np.array(v) for n, v in pub.items()}; pri = {n: np.array(v) for n, v in pri.items()}
ref = 'envio17'
print('Agosto completo, %d particiones 30/70. Diferencias contra envio17:' % B)
print('%-32s %9s %10s %10s %9s %9s' % ('receta', 'dif real', 'sd público', 'sd privado', 'corr p/p', 'P(signo)'))
for n in S:
    full = auc(y, S[n]) - auc(y, S[ref])
    if n == ref:
        print('%-32s AUC %.5f; sd del AUC absoluto: público %.5f, privado %.5f, privado-público %.5f' % (
            n, auc(y, S[n]), pub[n].std(), pri[n].std(), (pri[n] - pub[n]).std())); continue
    dp = pub[n] - pub[ref]; dq = pri[n] - pri[ref]
    print('%-32s %+9.5f %10.5f %10.5f %9.2f %9.2f' % (n, full, dp.std(), dq.std(), np.corrcoef(dp, dq)[0, 1],
                                                     np.mean(np.sign(dp) == np.sign(dq))))
