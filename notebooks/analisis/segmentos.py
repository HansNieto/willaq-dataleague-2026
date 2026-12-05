"""AUC de la mezcla tipo envio29 y de cada componente por segmento, en agosto honesto (vie 4 dic, madrugada).
Busca segmentos donde un componente rinda claramente distinto (pista para modelos o variables por segmento).
Correr desde la raíz del proyecto: python analisis/segmentos.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr
ev = tr.index[tr.MI == 3]; d = tr.loc[ev].copy(); yv = d.TARGET.astype(int).values
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
C = {k: rk(prob(f'oofL_{k}_fs_completo')) for k in ('xgb', 'cat_todas', 'prof', 'l127')}
C['tabicl'] = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
C['mezcla'] = (C['xgb'] + 2 * C['cat_todas'] + C['prof'] + 4 * C['l127'] + 6 * C['tabicl']) / 14
d['seg_nuevo'] = np.where(d.D1_SALCAP_TOT_RCC.isna(), 'nuevo', 'con_hist')
d['seg_pend'] = pd.cut(d.MESES_PENDIENTES_MAX, [-1, 1, 3, 12, 1e9], labels=['1', '2-3', '4-12', '>12']).astype(str)
d['seg_sale'] = d.SALE1.map({0: 'queda', 1: 'sale'}).fillna('?')
d['seg_edad'] = pd.cut(d.EDAD, [0, 30, 45, 60, 200], labels=['<30', '30-45', '45-60', '60+']).astype(str)
d['seg_ent'] = pd.cut(d.NROENT_TOT_RCC, [-1, 1, 2, 4, 1e9], labels=['1', '2', '3-4', '5+']).astype(str)
filas = []
for s in ('seg_nuevo', 'seg_pend', 'seg_sale', 'seg_edad', 'seg_ent'):
    for v, g in d.groupby(s):
        i = d.index.get_indexer(g.index); yy = yv[i]
        if yy.min() == yy.max() or len(i) < 500: continue
        filas.append({'segmento': s[4:], 'valor': v, 'n': len(i), 'tasa': yy.mean(), **{k: roc_auc_score(yy, c[i]) for k, c in C.items()}})
T = pd.DataFrame(filas)
pd.set_option('display.width', 200)
print(T.round(4).to_string(index=False))
print('total', {k: round(roc_auc_score(yv, c), 5) for k, c in C.items()})
