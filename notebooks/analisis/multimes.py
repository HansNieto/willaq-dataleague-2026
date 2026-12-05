"""Validación en varios meses, como en el DataFest BCP (allí nada se elegía mirando un solo mes).
Folds nuevos (agosto ya está en los oofL_*):
  jun     : entrena mayo -> predice junio
  jul_rec : entrena mayo-junio -> predice las filas de julio reconstruidas, con la etiqueta limpia (YL)
Componentes de la mezcla con la misma configuración que en agosto honesto (3 semillas por modelo):
  arboles : xgb (Optuna, 300 rondas), cat (400), prof (63 hojas, 300), l127 (127 hojas, 400), l511 (511 hojas, 250)
  tabicl  : contexto al azar 10000/mes semilla 42 y 5000/mes semillas 7 y 2026 (como tabicl_mix)
Uso (desde la raíz): python analisis/multimes.py arboles | tabicl
Salida: experimentos/oofM_<componente>_<fold>.parquet (columna p, índice = filas evaluadas)."""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, Y = L.filas_julio('rec'); COLS = E.SEL + D1COLS; SEM = (42, 7, 2026)
FOLDS = {'jun': (idx[tr.loc[idx, 'MI'].values < 1], tr.index[tr.MI == 1], tr.TARGET),
         'jul_rec': (idx[tr.loc[idx, 'MI'].values < 2], tr.index[(tr.MI == 2) & (tr.ORIG == 'reconstruido')], tr.YL)}


def guardar(nombre, fold, ev, p, yv, t0):
    pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofM_{nombre}_{fold}.parquet')
    print('%-8s %-6s AUC %.4f  %4.0f s' % (fold, nombre, roc_auc_score(yv, p), time.time() - t0), flush=True)


def arboles():
    import xgboost as xgb, lightgbm as lgb
    from catboost import CatBoostClassifier
    PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    PL = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
    LGB = {'prof': (dict(num_leaves=63, min_child_samples=100), 300), 'l127': (dict(num_leaves=127, min_child_samples=60), 400),
           'l511': (dict(num_leaves=511, min_child_samples=40), 250)}
    cats = [c for c in COLS if c in E.CAT]
    for fold, (a, ev, Yv) in FOLDS.items():
        ya = Y[a].astype(int).values; yv = Yv[ev].astype(int).values; Xa, Xe = tr.loc[a, COLS], tr.loc[ev, COLS]
        t0 = time.time(); da = xgb.DMatrix(Xa, ya, enable_categorical=True); de = xgb.DMatrix(Xe, enable_categorical=True)
        guardar('xgb', fold, ev, np.mean([xgb.train({**PX, 'seed': s}, da, 300).predict(de) for s in SEM], axis=0), yv, t0)
        for n, (pm, r) in LGB.items():
            t0 = time.time()
            guardar(n, fold, ev, np.mean([lgb.train({**PL, **pm, 'seed': s}, lgb.Dataset(Xa, ya), r).predict(Xe) for s in SEM], axis=0), yv, t0)
        t0 = time.time(); Ca, Ce = Xa.copy(), Xe.copy()
        for c in cats:
            Ca[c] = Ca[c].astype(object).fillna('NA').astype(str); Ce[c] = Ce[c].astype(object).fillna('NA').astype(str)
        guardar('cat', fold, ev, np.mean([CatBoostClassifier(iterations=400, learning_rate=.08, depth=6, l2_leaf_reg=5, thread_count=16,
                random_seed=s, verbose=False).fit(Ca, ya, cat_features=cats).predict_proba(Ce)[:, 1] for s in SEM], axis=0), yv, t0)


def tabicl():
    os.environ['HF_HUB_OFFLINE'] = '1'
    import gc, torch; torch.set_num_threads(16)
    from tabicl import TabICLClassifier

    def X(d):
        z = d[E.SEL].copy()
        for c in z.columns:
            if c in E.CAT: z[c] = z[c].cat.codes
        return z.astype('float32')
    for fold, (a, ev, Yv) in FOLDS.items():
        ya = Y[a].astype(int).values; yv = Yv[ev].astype(int).values; Xa, Xe = X(tr.loc[a]), X(tr.loc[ev])
        ta = tr.loc[a, ['MI']].reset_index(drop=True); ps = {}
        for n, s in ((10000, 42), (5000, 7), (5000, 2026)):
            t0 = time.time()
            pos = ta.groupby('MI', group_keys=False).apply(lambda g: g.sample(min(n, len(g)), random_state=s)).index.values
            m = TabICLClassifier(n_estimators=4, kv_cache=True, device='cpu', random_state=s, batch_size=1).fit(Xa.iloc[pos], ya[pos])
            ps[(n, s)] = np.concatenate([m.predict_proba(Xe.iloc[c])[:, 1] for c in np.array_split(np.arange(len(Xe)), 17)])
            guardar(f'tab{n}_s{s}', fold, ev, ps[(n, s)], yv, t0); del m; gc.collect()
        guardar('tab', fold, ev, (2 * ps[(10000, 42)] + ps[(5000, 7)] + ps[(5000, 2026)]) / 4, yv, time.time())


if __name__ == '__main__':
    globals()[sys.argv[1]]()
