"""Como analisis/fe_salida2.py pero con 5 semillas y eligiendo qué variables nuevas entran (argumento: nuevo | nuevo_psale | todo).
Sigue a analisis/fe_salida.py: las 4 variables nuevas ('nuevo', 'venc', 'pend_rel', 'psale') en los TRES árboles rápidos de
la mezcla (LGB prof, LGB 127 hojas, XGB Optuna), con las mismas semillas con y sin ellas (3 por modelo), y la mezcla tipo
envio28 con los tres cambiados a la vez. CatBoost queda igual (el de 77 variables, 3 semillas).
Correr desde la raíz del proyecto: python analisis/fe_salida3.py nuevo"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
SEM = (42, 7, 2026, 1, 99)
t0 = time.time()


def nuevas(d, s_rows, ys, destino):
    """Agrega nuevo, venc, pend_rel y psale. psale: validación cruzada por cliente en s_rows; modelo completo en destino."""
    d['nuevo'] = np.where(d.MI == 0, np.nan, d['D1_SALCAP_TOT_RCC'].isna().astype(float))
    d['venc'] = d.PLAZO_MESES_MIN_ORI - d.MESES_VIG_CREORI_MIN
    d['pend_rel'] = d.MESES_PENDIENTES_MAX / d.PLAZO_PROM_MESES_ENT.replace(0, np.nan)
    Ps = {**LP, 'num_leaves': 63, 'min_child_samples': 100}
    d['psale'] = np.nan; q = np.zeros(len(s_rows))
    for i, j in GroupKFold(5).split(s_rows, ys, d.loc[s_rows, 'HUELLA'].values):
        q[j] = np.mean([lgb.train({**Ps, 'seed': s}, lgb.Dataset(d.loc[s_rows[i], cols], ys[i]), 300).predict(d.loc[s_rows[j], cols]) for s in (42, 7)], 0)
    d.loc[s_rows, 'psale'] = q
    d.loc[destino, 'psale'] = np.mean([lgb.train({**Ps, 'seed': s}, lgb.Dataset(d.loc[s_rows, cols], ys), 300).predict(d.loc[destino, cols]) for s in (42, 7)], 0)


s_rows = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
nuevas(tr, s_rows, tr.SALE1[s_rows].astype(int).values, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
NUE = ['nuevo', 'venc', 'pend_rel', 'psale']
TAG = sys.argv[1] if len(sys.argv) > 1 else 'nuevo'
NUE_SEL = {'nuevo': ['nuevo'], 'nuevo_psale': ['nuevo', 'psale'], 'todo': NUE}[TAG]
print('variables nuevas:', NUE_SEL)
PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}


def corre(modelo, c):
    if modelo == 'xgb':
        dx = xgb.DMatrix(tr.loc[a, c], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev, c], enable_categorical=True)
        return np.mean([xgb.train({**PX, 'seed': s}, dx, 340).predict(de) for s in SEM], 0)
    hojas, mcs, n = {'prof': (63, 100, 300), 'l127': (127, 60, 400)}[modelo]
    return np.mean([lgb.train({**LP, 'num_leaves': hojas, 'min_child_samples': mcs, 'seed': s}, lgb.Dataset(tr.loc[a, c], ya), n)
                    .predict(tr.loc[ev, c]) for s in SEM], 0)


Q0, Q1 = {}, {}
for m in ('prof', 'l127', 'xgb'):
    Q0[m] = corre(m, cols); Q1[m] = corre(m, cols + NUE_SEL)
    r0, r1 = auc3(Q0[m]), auc3(Q1[m])
    print('%-5s sin %.5f (h1 %.5f) | con %.5f (h1 %.5f) | dif %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        m, r0[0], r0[2], r1[0], r1[2], *(r1 - r0), time.time() - t0), flush=True)
    pd.Series(Q1[m], index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_{m}5_fesalida_{TAG}_completo.parquet')
t8 = np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0)
cat = rk(prob('oofL_cat_todas_completo'))
mz = lambda Q: auc3((rk(Q['xgb']) + 2 * cat + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * rk(t8)) / 14)
b0, b1 = mz(Q0), mz(Q1)
print('mezcla tipo envio28 (5 semillas): sin %.5f (h0 %.5f, h1 %.5f) | con las variables nuevas %.5f | dif %+.5f (h0 %+.5f, h1 %+.5f)' % (
    *b0, b1[0], *(b1 - b0)))
