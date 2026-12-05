"""¿Cuántos árboles con 4 meses de entrenamiento? (vie 4 dic, mediodía). El final entrena con mayo-agosto (4 meses) con el mismo
número de árboles que se eligió con 3 meses (prof 300, l127 400, lr 0.05). Si el óptimo crece con los meses de datos, en
septiembre convendría escalar. Agosto honesto con las variables de envio32 (SEL + D1 + nuevo/psale + D2 + 22 extra):
  - entrenar con junio-julio (2 meses) y con mayo-julio (3 meses), 2 semillas, y medir el AUC de agosto cada 50 árboles.
Correr desde la raíz del proyecto: python analisis/arboles_vs_meses.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2

t0 = time.time()
tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
c4 = cols + salida.NUEVAS + D2COLS + EXTRA
print('variables listas %.0fs' % (time.time() - t0), flush=True)

LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
CF = dict(prof=(63, 100, 300), l127=(127, 60, 400))
IT = list(range(100, 1001, 50))
for k, (hojas, mcs, n_prod) in CF.items():
    for meses, filas in (('jun-jul', a[tr.loc[a, 'MI'].values >= 1]), ('may-jul', a)):
        curva = np.zeros(len(IT))
        for s in (42, 7):
            m = lgb.train({**LP, 'num_leaves': hojas, 'min_child_samples': mcs, 'seed': s}, lgb.Dataset(tr.loc[filas, c4], Y[filas].astype(int).values), IT[-1])
            curva += np.array([roc_auc_score(yv, m.predict(tr.loc[ev, c4], num_iteration=i)) for i in IT]) / 2
        j = int(np.argmax(curva)); jp = IT.index(n_prod)
        print('%-5s %-8s filas %6d | óptimo %4d árboles AUC %.5f | producción %d: %.5f (%+.5f) | curva %s  %.0fs' % (
            k, meses, len(filas), IT[j], curva[j], n_prod, curva[jp], curva[jp] - curva[j],
            ' '.join('%d:%.4f' % (i, c) for i, c in zip(IT[::2], curva[::2])), time.time() - t0), flush=True)
