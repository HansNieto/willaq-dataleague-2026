"""¿Suma la etiqueta del mes anterior del mismo cliente (prevT) como variable aprendida? Junio y julio tienen prevT de 1 mes
(junio: etiqueta de mayo = desembolso en junio; julio: etiqueta de junio = desembolso en julio), como septiembre (etiqueta de
agosto). Agosto no sirve: la etiqueta de julio trae la ventana de 2 meses y se pisa con la de agosto.
Entrena LGB en mayo + junio y evalúa en julio, con y sin prevT. Correr desde la raíz del proyecto: python analisis/prevt_jul.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr.copy()
u = ~tr.duplicated(['HUELLA', 'MI'], keep=False)
p = tr.loc[u, ['HUELLA', 'MI', 'TARGET']].copy(); p['MI'] += 1
m = tr[['HUELLA', 'MI']].reset_index().merge(p.rename(columns={'TARGET': 'prevT'}), on=['HUELLA', 'MI'], how='left').set_index('index').loc[tr.index]
tr['prevT'] = m.prevT.where(u).astype(float)
for k in range(4):
    s = tr[tr.MI == k]
    print('mes %d: prevT disponible %.3f; P(T|prevT=1) %.3f, P(T|prevT=0) %.3f' % (k, s.prevT.notna().mean(), s.TARGET[s.prevT == 1].mean(), s.TARGET[s.prevT == 0].mean()))
a = tr.index[tr.MI < 2]; v = tr.index[tr.MI == 2]
ya, yv = tr.TARGET[a].astype(int).values, tr.TARGET[v].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[v, 'HUELLA'], index=False).values % 2
auc3 = lambda q: np.array([roc_auc_score(yv, q), roc_auc_score(yv[h == 0], q[h == 0]), roc_auc_score(yv[h == 1], q[h == 1])])
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16, num_leaves=63, min_child_samples=100)
cols = E.SEL + D1COLS
fit = lambda c: np.mean([lgb.train({**LP, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), 300).predict(tr.loc[v, c]) for s in (42, 7, 2026)], 0)
b = auc3(fit(cols)); r = auc3(fit(cols + ['prevT']))
print('julio: sin prevT %.5f | con prevT %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)' % (b[0], r[0], *(r - b)))
