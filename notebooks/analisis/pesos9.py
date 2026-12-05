"""¿Cuánto suma EBM (analisis/ebm.py) a las mezclas de envio17 y envio18 en agosto honesto?
Uso (desde la raíz): python analisis/pesos9.py ebm_ago_b16_i10 [otra_variante ...]   (archivos experimentos/<nombre>_pred.npy)
Guarda cada variante como experimentos/oofL_<nombre>_rec.parquet (índice = filas de agosto), como los demás OOF."""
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
z = np.load(E.OUT / 'ebm_ago.npz'); assert (z['idx_ev'] == np.asarray(ev)).all()

tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
C = dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
         l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), l511=rk(prob('oofL_memo_l511_m40_250_d1_rec')), tab=rk(tab),
         cli=rk(prob('oofL_tabicl_cli_s42_rec')))
mez = lambda w: sum(v * C[k] for k, v in w.items() if v) / sum(w.values())
REF = {'envio17': dict(xgb=1, cat=2, prof=1, l127=4, tab=3),
       'envio18': dict(xgb=1, cat=2, prof=1, l127=2, l511=2, tab=3)}
for n in sys.argv[1:]:
    p = np.load(E.OUT / f'{n}_pred.npy')
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_{n}_rec.parquet')
    C[n] = rk(p)
    print('\n%s solo: %.4f | spearman con LGB prof %.3f, LGB 127 %.3f, XGB %.3f, Cat %.3f, TabICL %.3f, mezcla envio17 %.3f' % (
        n, roc_auc_score(yv, p), sp(p, C['prof']), sp(p, C['l127']), sp(p, C['xgb']), sp(p, C['cat']), sp(p, C['tab']),
        sp(p, mez(REF['envio17']))))
    for rn, w0 in REF.items():
        ref = auc3(mez(w0)); print('  %s %.5f (h0 %.5f h1 %.5f)' % (rn, *ref))
        for w in (1, 2, 3, 4, 6):
            r = auc3(mez({**w0, n: w}))
            print('    + %s peso %d: %.5f  %+.5f (h0 %+.5f h1 %+.5f)' % (n, w, r[0], r[0] - ref[0], r[1] - ref[1], r[2] - ref[2]))
