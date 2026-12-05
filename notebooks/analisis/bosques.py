"""ExtraTrees y RandomForest como componentes nuevos de la mezcla (vie 4 dic, ~2:15 pm): árboles al azar, de otra familia que
los boosting, con las 95 variables de envio32. Agosto honesto: solos y sumados a la mezcla tipo envio32 (peso 1 y 2 de 15-16).
Correr desde la raíz del proyecto: python analisis/bosques.py"""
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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
B = rk(prob('oofL_xgb_fsd2t_completo')) + 2 * rk(prob('oofL_cat_todas_fsd2_completo')) + rk(prob('oofL_prof_fsd2t_completo')) + 4 * rk(prob('oofL_l127_fsd2t_completo')) + 6 * t8
b = auc3(B / 14)
print('mezcla envio32: %.5f (h0 %.5f, h1 %.5f)' % tuple(b), flush=True)
num = lambda d: pd.DataFrame({c: (d[c].cat.codes.replace(-1, np.nan) if isinstance(d[c].dtype, pd.CategoricalDtype) else d[c]) for c in c4}).astype('float32').values
Xa, Xv = num(tr.loc[a]), num(tr.loc[ev])
for nombre, M in (('ExtraTrees', ExtraTreesClassifier(n_estimators=400, min_samples_leaf=30, max_features=0.35, n_jobs=16, random_state=0)),
                  ('RandomForest', RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features=0.25, max_samples=0.5, n_jobs=16, random_state=0))):
    p = M.fit(Xa, y1).predict_proba(Xv)[:, 1]
    r = auc3(p)
    print('%-12s solo %.5f (h0 %.5f, h1 %.5f)  %.0fs' % (nombre, *r, time.time() - t0), flush=True)
    for w in (1, 2):
        m = auc3((B + w * rk(p)) / (14 + w))
        print('   + peso %d: %+.5f (h0 %+.5f, h1 %+.5f)' % (w, *(m - b)), flush=True)
