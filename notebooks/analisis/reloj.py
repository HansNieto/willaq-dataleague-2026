"""Para cada variable numérica: ¿su delta (t − t−1) es un 'reloj' que identifica el mes? AUC adversarial por variable
entre transiciones consecutivas. Y cuántas filas tienen delta distinto de 0."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
d = E.df.copy()
un = ~d.duplicated(['HUELLA','MI'], keep=False)
num = [c for c in d.columns if c not in E.CAT + ['ID_REGISTRO','FECHA','TARGET','SET','HUELLA','MES','MI'] and d[c].dtype.kind in 'fi']
prev = d.loc[un, ['HUELLA','MI'] + num].copy(); prev['MI'] += 1
m = d[['HUELLA','MI']].reset_index().merge(prev, on=['HUELLA','MI'], how='left', suffixes=('','_p')).set_index('index').loc[d.index]
rows = []
for c in num:
    dl = (d[c] - m[c]).where(un)
    ok = dl.notna()
    r = {'var': c, 'nz': (dl[ok] != 0).mean()}
    for a, b in ((1,2),(2,3),(3,4)):
        s = ok & d.MI.isin([a,b])
        r[f'adv{a}{b}'] = roc_auc_score((d.MI[s]==b).astype(int), dl[s])
    r['adv_max'] = max(abs(r[k]-.5) for k in ('adv12','adv23','adv34')) + .5
    rows.append(r)
R = pd.DataFrame(rows).sort_values('adv_max', ascending=False)
pd.set_option('display.width', 200)
print(R.round(3).to_string(index=False))
R.to_csv(E.OUT/'deltas_reloj.csv', index=False)
