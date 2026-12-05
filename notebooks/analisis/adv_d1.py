import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import exp_limpio as L, experimentos as E
from historia import D1COLS
d = L.DF
print('Fracción de deltas = 0 y media del |delta| por transición de mes (filas enlazadas):')
rows = []
for m, nm in ((1,'may→jun'),(2,'jun→jul'),(3,'jul→ago'),(4,'ago→sep')):
    s = d[(d.MI==m) & d['D1_SALCAP_TOT_RCC'].notna()]
    rows.append(pd.Series({c.replace('D1_',''): (s[c]==0).mean() for c in D1COLS}, name=nm))
print(pd.DataFrame(rows).T.round(3).to_string())
def adv(m1, m2, cols):
    s = d[d.MI.isin([m1, m2])]; X = s[cols]; yy = (s.MI==m2).astype(int).values; oof = np.zeros(len(s))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=0).split(X, yy):
        mm = lgb.train(dict(objective='binary', verbose=-1, num_threads=16, learning_rate=.05, num_leaves=31), lgb.Dataset(X.iloc[a], yy[a]), 200)
        oof[b] = mm.predict(X.iloc[b])
    return roc_auc_score(yy, oof)
print('\nAUC adversarial (¿se distinguen los meses?)')
for m1, m2 in ((2,3),(3,4)):
    print(' %d vs %d | solo deltas: %.4f | SEL: %.4f' % (m1, m2, adv(m1, m2, D1COLS), adv(m1, m2, E.SEL)))
