"""TabICL en agosto honesto (julio limpio) con distinto tamaño de contexto por mes.
Uso (desde la raíz del proyecto): python analisis/tabicl_ctx.py <contexto_por_mes> <semilla> [<semilla> ...]
Guarda un OOF por semilla: experimentos/oofL_tabicl_ctx<n>_s<semilla>_<variante>.parquet
VARIANTE=completo usa julio 'completo' (exp_limpio.py); por defecto 'rec'.
Resultados (1 semilla, 42): 2500/mes 0.7108 (251 s), 5000/mes 0.7155 (399 s)."""
import sys, os, time; sys.path.insert(0, os.getcwd())
os.environ['HF_HUB_OFFLINE'] = '1'
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
torch.set_num_threads(16)
from tabicl import TabICLClassifier
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

VAR = os.environ.get('VARIANTE', 'rec')
tr = L.tr; idx, y = L.filas_julio(VAR)
DELTAS = os.environ.get('DELTAS') == '1'   # DELTAS=1: usa también los deltas D1 del cliente
from historia import D1COLS
COLS = E.SEL + (D1COLS if DELTAS else [])
PRE = 'tabicl_d1_ctx' if DELTAS else 'tabicl_ctx'


def X(dd):
    z = dd[COLS].copy()
    for c in z.columns:
        if c in E.CAT: z[c] = z[c].cat.codes
    return z.astype('float32')


a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]
Xa = X(tr.loc[a]); ya = y[a].astype(int).values; Xe = X(tr.loc[ev]); yv = tr.TARGET[ev].astype(int).values
ta = tr.loc[a, ['MI']].reset_index(drop=True)
n = int(sys.argv[1])
for s in map(int, sys.argv[2:]):
    t = time.time()
    pos = ta.groupby('MI', group_keys=False).apply(lambda g: g.sample(min(n, len(g)), random_state=s)).index.values
    m = TabICLClassifier(n_estimators=4, kv_cache=True, device='cpu', random_state=s).fit(Xa.iloc[pos], ya[pos])
    p = np.concatenate([m.predict_proba(Xe.iloc[c])[:, 1] for c in np.array_split(np.arange(len(Xe)), 17)])
    print('%s contexto %d/mes semilla %d: AUC %.4f  %ds' % (PRE, n, s, roc_auc_score(yv, p), time.time() - t), flush=True)
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_{PRE}{n}_s{s}_{VAR}.parquet')
