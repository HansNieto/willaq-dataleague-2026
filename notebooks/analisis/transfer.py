import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import experimentos as E
tr = E.df[E.df.SET=='train'].copy()
g = (pd.util.hash_pandas_object(tr.HUELLA, index=False).values % 2).astype(int)   # clientes A/B disjuntos
y = tr.TARGET.values.astype(int); mi = tr.MI.values; X = tr[E.SEL]
P = {'objective':'binary','verbose':-1,'num_threads':16,'seed':1, **E.p_lgb_optuna()}
N = 250
def fit_pred(mask_tr, mask_ev, w=None):
    m = lgb.train(P, lgb.Dataset(X[mask_tr], y[mask_tr], weight=None if w is None else w[mask_tr]), N)
    return m.predict(X[mask_ev])
def auc_cruzado(meses_tr, mes_ev, w=None):
    a = []
    for s in (0,1):
        mt = np.isin(mi, meses_tr) & (g==s); me = (mi==mes_ev) & (g!=s)
        a.append(roc_auc_score(y[me], fit_pred(mt, me, w)))
    return np.mean(a)
nom = ['may','jun','jul','ago']
print('Matriz: fila = mes de entrenamiento, columna = mes evaluado (clientes distintos)')
M = pd.DataFrame([[auc_cruzado([i], j) for j in range(4)] for i in range(4)], index=nom, columns=nom)
print(M.round(4))
print('\nDejar un mes fuera (clientes distintos): con vs sin agosto / julio')
for j in range(3):
    otros = [k for k in range(4) if k != j]
    r = {'todos': auc_cruzado(otros, j),
         'sin_ago': auc_cruzado([k for k in otros if k != 3], j)}
    if j != 2: r['sin_jul'] = auc_cruzado([k for k in otros if k != 2], j)
    print(nom[j], {k: round(v, 4) for k, v in r.items()})
