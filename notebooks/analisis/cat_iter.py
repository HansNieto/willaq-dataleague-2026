"""CatBoost de envio29 (cat_todas con nuevo + psale) en agosto honesto: ¿conviene otro número de iteraciones o más profundidad
ahora que julio es 'completo' (los parámetros se ajustaron el 3 dic con julio 'rec')? Un entrenamiento largo por semilla y
predicciones por etapas (ntree_end). Semillas 42, 7, 2026, como el OOF de producción (oofL_cat_todas_fs_completo = 1340 its).
Correr desde la raíz del proyecto: python analisis/cat_iter.py"""
import sys, os, json, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS

tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
t0 = time.time()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
J = json.load(open(E.OUT / 'tune_cat_mejor.json'))
C = E.SEL + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + D1COLS + salida.NUEVAS
cats = [c for c in C if c in E.CAT]; Ca, Ce = tr.loc[a, C].copy(), tr.loc[ev, C].copy()
for c in cats:
    Ca[c] = Ca[c].astype(object).fillna('NA').astype(str); Ce[c] = Ce[c].astype(object).fillna('NA').astype(str)
print('datos listos %.0fs; parámetros de producción %s, %d its' % (time.time() - t0, J['params'], J['its']), flush=True)

t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
R = {k: rk(prob(f'oofL_{k}_fs_completo')) for k in ('xgb', 'prof', 'l127', 'cat_todas')}
base = auc3((R['xgb'] + 2 * R['cat_todas'] + R['prof'] + 4 * R['l127'] + 6 * t8) / 14)
ref = auc3(prob('oofL_cat_todas_fs_completo'))
print('producción: cat solo %.5f (h0 %.5f, h1 %.5f), mezcla envio29 %.5f (h0 %.5f, h1 %.5f)' % (*ref, *base), flush=True)
ETAPAS = (1000, 1340, 1800, 2300, 2800)
for depth in (5, 6):
    P = {**J['params'], 'depth': depth}
    acum = {e: [] for e in ETAPAS}
    for s in (42, 7, 2026):
        m = CatBoostClassifier(iterations=max(ETAPAS), thread_count=16, random_seed=s, verbose=False, **P).fit(Ca, ya, cat_features=cats)
        for e in ETAPAS:
            acum[e].append(m.predict_proba(Ce, ntree_end=e)[:, 1])
        print('  depth %d semilla %d lista  %.0fs' % (depth, s, time.time() - t0), flush=True)
    for e in ETAPAS:
        p = np.mean(acum[e], 0); r = auc3(p)
        mz = auc3((R['xgb'] + 2 * rk(p) + R['prof'] + 4 * R['l127'] + 6 * t8) / 14)
        print('depth %d its %4d: solo %.5f (dif h0 %+.5f, h1 %+.5f) | mezcla %+.5f (h0 %+.5f, h1 %+.5f)' % (
            depth, e, r[0], *(r - ref)[1:], *(mz - base)), flush=True)
