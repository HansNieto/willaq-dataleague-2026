import sys, os; sys.path.insert(0, os.getcwd())
os.environ['HF_HUB_OFFLINE'] = '1'
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
torch.set_num_threads(16)
from tabicl import TabICLClassifier
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
tr = L.tr; idx, y = L.filas_julio('rec')
def X(dd):
    z = dd[E.SEL].copy()
    for c in z.columns:
        if c in E.CAT: z[c] = z[c].cat.codes
    return z.astype('float32')
a = idx[tr.loc[idx,'MI'].values < 3]; ev = tr.index[tr.MI==3]
Xa = X(tr.loc[a]); ya = y[a].astype(int).values; Xe = X(tr.loc[ev]); out = []
ta = tr.loc[a, ['MI']].reset_index(drop=True)
for s in (42, 7, 2026):
    pos = ta.groupby('MI', group_keys=False).apply(lambda g: g.sample(2500, random_state=s)).index.values
    m = TabICLClassifier(n_estimators=4, kv_cache=True, device='cpu', random_state=s).fit(Xa.iloc[pos], ya[pos])
    out.append(np.concatenate([m.predict_proba(Xe.iloc[c])[:, 1] for c in np.array_split(np.arange(len(Xe)), 17)]))
    print('semilla', s, 'AUC %.4f' % roc_auc_score(tr.TARGET[ev], out[-1]), flush=True)
p = pd.Series(np.mean(out, 0), index=ev)
print('TabICL agosto honesto (3 semillas): %.4f' % roc_auc_score(tr.TARGET[ev], p))
p.rename('p').to_frame().to_parquet(E.OUT/'oofL_tabicl_rec.parquet')
