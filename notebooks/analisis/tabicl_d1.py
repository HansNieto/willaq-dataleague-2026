"""TabICL con deltas: (1) agosto honesto (contexto may+jun+jul_rec)  (2) septiembre (contexto may..ago con julio limpio)."""
import sys, os; sys.path.insert(0, os.getcwd())
os.environ['HF_HUB_OFFLINE'] = '1'
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
torch.set_num_threads(16)
from tabicl import TabICLClassifier
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS
COLS = E.SEL + D1COLS
tr = L.tr; idx, y = L.filas_julio('rec'); te = L.DF[L.DF.SET=='test']
def X(dd):
    z = dd[COLS].copy()
    for c in z.columns:
        if c in E.CAT: z[c] = z[c].cat.codes
    return z.astype('float32')
def correr(a_idx, Xe, seeds=(42, 7, 2026)):
    Xa = X(tr.loc[a_idx]); ya = y[a_idx].astype(int).values; ta = tr.loc[a_idx, ['MI']].reset_index(drop=True); out = []
    for s in seeds:
        pos = ta.groupby('MI', group_keys=False).apply(lambda g: g.sample(2500, random_state=s)).index.values
        m = TabICLClassifier(n_estimators=4, kv_cache=True, device='cpu', random_state=s).fit(Xa.iloc[pos], ya[pos])
        out.append(np.concatenate([m.predict_proba(Xe.iloc[c])[:, 1] for c in np.array_split(np.arange(len(Xe)), 17)]))
        print('  semilla', s, flush=True)
    return np.mean(out, 0)
ev = tr.index[tr.MI==3]
p = correr(idx[tr.loc[idx,'MI'].values < 3], X(tr.loc[ev]))
print('TabICL+deltas agosto honesto: %.4f' % roc_auc_score(tr.TARGET[ev], p), flush=True)
pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT/'oofL_tabicl_d1_rec.parquet')
pt = correr(idx, X(te))
pd.DataFrame({'ID_REGISTRO': te.ID_REGISTRO.values, 'p': pt}).to_parquet(E.OUT/'testL_rec_tabicl_d1.parquet', index=False)
print('guardado test tabicl_d1', flush=True)
