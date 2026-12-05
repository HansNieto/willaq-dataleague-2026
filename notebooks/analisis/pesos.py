"""Pesos de la mezcla por ranking optimizados en agosto honesto (julio limpio). Estabilidad: dos mitades de clientes."""
import sys, os, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
tr = L.tr; ev = tr.index[tr.MI==3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev,'HUELLA'], index=False).values % 2)
C = {'xgb_d1': 'oofL_xgb_d1x3_rec', 'lgb_d1': 'oofL_lgb_d1x3_rec', 'cat_d1': 'oofL_cat_d1_rec', 'tabicl': 'oofL_tabicl_rec', 'prof300': None}
R = {}
for k, f in C.items():
    if f is None:
        p = (pd.read_parquet(E.OUT/'oofL_lgbprof200_d1_rec.parquet').p + pd.read_parquet(E.OUT/'oofL_lgbprof400_d1_rec.parquet').p) / 2
    else:
        p = pd.read_parquet(E.OUT/f'{f}.parquet').p
    R[k] = p[ev].rank(pct=True).values
    print('%-8s %.4f' % (k, roc_auc_score(yv, R[k])))
K = list(R); res = []
for w in itertools.product(range(0, 11), repeat=len(K)):
    if sum(w) != 10: continue
    s = sum(wi * R[k] for wi, k in zip(w, K))
    res.append((*w, roc_auc_score(yv, s), roc_auc_score(yv[half==0], s[half==0]), roc_auc_score(yv[half==1], s[half==1])))
D = pd.DataFrame(res, columns=K + ['auc', 'h0', 'h1']).sort_values('auc', ascending=False)
ref = D[(D.xgb_d1==3)&(D.lgb_d1==3)&(D.cat_d1==2)&(D.tabicl==2)&(D.prof300==0)]
print('\nreceta envio13 (3/3/2/2/0):'); print(ref.round(4).to_string(index=False))
print('\nmejores:'); print(D.head(12).round(4).to_string(index=False))
for k in K:
    print('mejor sin %-8s %.4f' % (k, D[D[k]==0].auc.max()))
