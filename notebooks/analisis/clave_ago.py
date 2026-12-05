"""Agosto honesto con la llave de cliente mejorada (clave.py, vie 4 dic ~12:50 pm). Correr desde la raíz del proyecto:
  CLAVE=k2 python analisis/clave_ago.py        (sin CLAVE reproduce los oofL de producción)
Entrena con mayo-julio 'completo' los 3 árboles de envio32 con las semillas de producción (LGB prof 300 y LGB 127 400 árboles
a 10 semillas; XGB 340 rondas a 3 semillas, como oofL_xgb_fsd2t_completo) y las 95 variables (_fsd2t): SEL + D1 + nuevo/psale
+ D2 + extra, todas recalculadas con la llave. Mezcla con el CatBoost y el TabICL de 8 corridas de producción (huella de
siempre) y compara contra envio32 (0.72848). Las mitades h0/h1 usan la huella ORIGINAL, para que sean las mismas siempre.
CAT=1 también reentrena CatBoost 'todas' (10 semillas, ~10 min). Salida: experimentos/clave_ago_<CLAVE>.npz"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2
from features import huella

t0 = time.time(); CL = os.environ.get('CLAVE', 'huella')
tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]
if os.environ.get('SIN_MARCADAS') == '1':   # sin las filas de la regla del ingreso (clave.marca_ingreso): la regla ya las pone arriba
    from clave import clave_cliente, marca_ingreso
    _n1, _n2 = marca_ingreso(E.df, clave_cliente(E.df, huella(E.df)))
    fuera = (_n1 | _n2).reindex(a).values
    print('SIN_MARCADAS: se sacan %d filas de entrenamiento (TARGET %.3f)' % (fuera.sum(), Y[a][fuera].mean()), flush=True)
    a = a[~fuera]; CL += '_sinmarca'
ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
H0 = huella(E.df)
h = pd.util.hash_pandas_object(H0.loc[ev], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
te = L.DF.index[L.DF.MI == 4]
print('[%s] filas de julio en entrenamiento: %d | con D1 en agosto: %.4f | en septiembre: %.4f' % (
    CL, (tr.loc[a, 'MI'] == 2).sum(), tr.loc[ev, 'D1_SALCAP_TOT_RCC'].notna().mean(), L.DF.loc[te, 'D1_SALCAP_TOT_RCC'].notna().mean()), flush=True)
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
print('SALE1 conocido: %d filas, tasa de salida %.4f' % (len(fs), tr.loc[fs, 'SALE1'].mean()), flush=True)
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
sal_ago = tr.loc[ev, 'SALE1']; ok = sal_ago.notna().values
print('psale: AUC de salida en agosto %.4f' % roc_auc_score(sal_ago[ok].astype(int), tr.loc[ev, 'psale'].values[ok]), flush=True)
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns]
c2 = cols + salida.NUEVAS + D2COLS + EXTRA
if os.environ.get('D1X') == '1':   # deltas de las demás variables numéricas (como analisis/historia_completa.py, que con julio 'rec' no sumaba)
    from historia import LAG_VARS
    _d = E.df; _u = ~_d.duplicated(['HUELLA', 'MI'], keep=False)
    RELOJ = ['ANTIGÜEDAD_SF', 'EDAD', 'ANTIGUEDAD_PRIMER_DESEM_ENT', 'MESES_VIG_CREORI_MIN', 'INGRESO']
    _cand = [c for c in E.NUMS if c not in LAG_VARS and c not in RELOJ]
    _p = _d.loc[_u, ['HUELLA', 'MI'] + _cand].copy(); _p['MI'] += 1
    _m = _d[['HUELLA', 'MI']].reset_index().merge(_p, on=['HUELLA', 'MI'], how='left').set_index('index').loc[_d.index]
    _X = pd.DataFrame(index=_d.index)
    for c in _cand:
        v = (_d[c] - _m[c]).where(_u)
        if (v.groupby(_d.MI).median().loc[1:4].abs() > 1e-9).any(): continue   # fuera las que parecen reloj
        _X['D1X_' + c] = v
    tr = tr.join(_X.loc[tr.index]); c2 = c2 + list(_X.columns); CL += '_d1x'
    print('D1X: %d deltas nuevos' % _X.shape[1], flush=True)
print('variables listas %.0fs (%d variables)' % (time.time() - t0, len(c2)), flush=True)
S10 = (42, 7, 2026, 1, 99, 123, 5, 11, 13, 17)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
arch = E.OUT / f'clave_ago_{CL}.npz'
P = dict(np.load(arch)) if arch.exists() else {}
for k, (hojas, mcs, n) in dict(prof=(63, 100, 300), l127=(127, 60, 400)).items():
    if k in P: continue
    P[k] = np.mean([lgb.train({**LP, 'num_leaves': hojas, 'min_child_samples': mcs, 'seed': s}, lgb.Dataset(tr.loc[a, c2], ya), n)
                    .predict(tr.loc[ev, c2]) for s in S10], 0)
    np.savez(arch, **P); print('%s listo %.0fs' % (k, time.time() - t0), flush=True)
if 'xgb' not in P:
    PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    dx = xgb.DMatrix(tr.loc[a, c2], ya, enable_categorical=True); de = xgb.DMatrix(tr.loc[ev, c2], enable_categorical=True)
    P['xgb'] = np.mean([xgb.train({**PX, 'seed': s}, dx, 340).predict(de) for s in (42, 7, 2026)], 0)
    np.savez(arch, **P); print('xgb listo %.0fs' % (time.time() - t0), flush=True)
if os.environ.get('CAT') == '1' and 'cat' not in P:
    from catboost import CatBoostClassifier
    import json
    pc = json.load(open(E.OUT / 'tune_cat_mejor.json'))   # mismos parámetros que final_limpio._cat_ajustado, 1340 iteraciones
    ccols = E.SEL + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + D1COLS + salida.NUEVAS + D2COLS
    cc = [c for c in ccols if c in E.CAT]
    Xa = tr.loc[a, ccols].copy(); Xe = tr.loc[ev, ccols].copy()
    for c in cc:
        Xa[c] = Xa[c].astype(object).fillna('NA').astype(str); Xe[c] = Xe[c].astype(object).fillna('NA').astype(str)
    print('CatBoost: %d variables, %d iteraciones' % (len(ccols), pc['its']), flush=True)
    acc = []
    for s in S10:
        m = CatBoostClassifier(iterations=pc['its'], thread_count=16, random_seed=s, verbose=False, **pc['params'])
        m.fit(Xa, ya, cat_features=cc); acc.append(m.predict_proba(Xe)[:, 1])
    P['cat'] = np.mean(acc, 0); np.savez(arch, **P); print('cat listo %.0fs' % (time.time() - t0), flush=True)

REF = dict(prof='oofL_prof_fsd2t_completo', l127='oofL_l127_fsd2t_completo', xgb='oofL_xgb_fsd2t_completo', cat='oofL_cat_todas_fsd2_completo')
for k in P:
    r = prob(REF[k])
    print('%-5s solo: %.5f (h0 %.5f, h1 %.5f) | producción %.5f | spearman %.5f' % (
        k, *auc3(P[k]), auc3(r)[0], pd.Series(P[k]).corr(pd.Series(r), method='spearman')), flush=True)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
t8 = rk(np.mean([np.load(f) for f in F8], 0))
W = dict(xgb=1, cat=2, prof=1, l127=4)
base = {k: rk(prob(REF[k])) for k in W}
nuevo = {k: rk(P[k]) if k in P else base[k] for k in W}
mz = lambda R: auc3((sum(W[k] * R[k] for k in W) + 6 * t8) / 14)
b, n = mz(base), mz(nuevo)
print('\nmezcla envio32 (huella): %.5f (h0 %.5f, h1 %.5f)' % tuple(b))
print('mezcla con llave %s:   %.5f (h0 %.5f, h1 %.5f)  dif %+.5f (h0 %+.5f, h1 %+.5f)' % (CL, *n, *(n - b)))
print('%.0fs' % (time.time() - t0))
