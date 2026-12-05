import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
tr = L.tr.copy()
uni = ~tr.duplicated(['HUELLA','MI'], keep=False)
# etiqueta limpia del mes anterior (julio limpio = YL; NaN si ambiguo)
ylim = tr.TARGET.where(tr.MI != 2, tr.YL)
prev = tr.loc[uni, ['HUELLA','MI']].assign(L1=ylim[uni].values); prev['MI'] += 1
ag = tr[tr.MI==3].reset_index().merge(prev, on=['HUELLA','MI'], how='left').set_index('index')
ag.loc[~uni[ag.index], 'L1'] = np.nan
p = pd.read_parquet(E.OUT/'oofL_xgb_rec.parquet').p[ag.index]
r = p.rank(pct=True); l = ag.L1.fillna(-1)
print('agosto honesto, modelo xgb rec: %.4f' % roc_auc_score(ag.TARGET, p))
print('P(ago=1 | jul limpio=1) %.3f  P(ago=1 | jul limpio=0) %.3f  sin enlace %.3f' % (ag.TARGET[l==1].mean(), ag.TARGET[l==0].mean(), ag.TARGET[l==-1].mean()))
for w in (-.1, -.05, -.02, .02, .05, .1, .25):
    print(' w=%+.2f  %.4f' % (w, roc_auc_score(ag.TARGET, r + w*(l==1) - .3*w*(l==0))))
