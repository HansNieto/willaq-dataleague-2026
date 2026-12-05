"""¿El +0.025 de 'TARGET del mes anterior' (prevT) en agosto es real o viene de la etiqueta de julio de 2 meses? (vie 4 dic ~3:35 pm,
verificación de las imágenes del usuario). En agosto honesto, LGB prof (3 semillas, variables de envio32) sin prevT, con prevT =
etiqueta de julio tal como viene (desembolso en ago O sep: se pisa con la de agosto) y con prevT = julio reconstruido a 1 mes
(YL: solo agosto, como será la etiqueta de agosto para septiembre). En entrenamiento, prevT de junio = mayo y de julio = junio.
Correr desde la raíz del proyecto: python analisis/prevt_artefacto.py"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2

t0 = time.time()
tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
c4 = cols + salida.NUEVAS + D2COLS + EXTRA

y1 = Y[a].astype(int).values
print('variables listas %.0fs' % (time.time() - t0), flush=True)
u = ~tr.duplicated(['HUELLA', 'MI'], keep=False)
def previo(col):
    p = tr.loc[u, ['HUELLA', 'MI']].copy(); p['v'] = tr.loc[u, col].astype(float); p['MI'] += 1
    return tr[['HUELLA', 'MI']].reset_index().merge(p, on=['HUELLA', 'MI'], how='left').set_index('index').loc[tr.index].v.where(u)
tr['prevT_dado'] = previo('TARGET')                       # julio tal como viene (2 meses) para las filas de agosto
tr['YL1'] = tr.TARGET.where(tr.MI != 2, tr.YL)             # julio a 1 mes (NaN donde no se reconstruye)
tr['prevT_1m'] = previo('YL1')
print('agosto: prevT dado disponible %.3f, P(T|1) %.3f, P(T|0) %.3f | prevT 1 mes disponible %.3f, P(T|1) %.3f, P(T|0) %.3f' % (
    tr.loc[ev, 'prevT_dado'].notna().mean(), tr.TARGET[ev][tr.loc[ev, 'prevT_dado'] == 1].mean(), tr.TARGET[ev][tr.loc[ev, 'prevT_dado'] == 0].mean(),
    tr.loc[ev, 'prevT_1m'].notna().mean(), tr.TARGET[ev][tr.loc[ev, 'prevT_1m'] == 1].mean(), tr.TARGET[ev][tr.loc[ev, 'prevT_1m'] == 0].mean()), flush=True)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16, num_leaves=63, min_child_samples=100)
def fit(c, col_ev=None):
    Xa = tr.loc[a, c].copy(); Xv = tr.loc[ev, c].copy()
    if col_ev:   # en entrenamiento prevT = mes anterior a 1 mes (mayo, junio); en agosto, la versión que se prueba
        Xa['prevT'] = tr.loc[a, 'prevT_dado']; Xv['prevT'] = tr.loc[ev, col_ev]
    return np.mean([lgb.train({**LP, 'seed': s}, lgb.Dataset(Xa, y1), 300).predict(Xv) for s in (42, 7, 2026)], 0)
b = auc3(fit(c4))
print('sin prevT: %.5f (h0 %.5f, h1 %.5f)' % tuple(b), flush=True)
for col, txt in (('prevT_dado', 'prevT = julio dado (2 meses)'), ('prevT_1m', 'prevT = julio a 1 mes (YL)')):
    r = auc3(fit(c4, col))
    print('%-30s %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (txt, r[0], *(r - b), time.time() - t0), flush=True)
