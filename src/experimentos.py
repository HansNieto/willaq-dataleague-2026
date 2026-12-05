"""Experimentos para subir el AUC de validación temporal (Reto 1, TwoData).

Validación temporal: may->jun, may-jun->jul, may-jul->ago. Métrica: AUC del mes validado, promedio de los 3.
Uso:  python experimentos.py <exp1> <exp2> ...    (sin argumentos corre todos)
Resultados: experimentos/resultados.csv y predicciones fuera de muestra en experimentos/oof_<exp>.parquet
"""
import sys, os, json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score
from features import cargar, crear_variables, huella, CAT, D

from rutas import EXP as OUT, MODELS
OUT.mkdir(exist_ok=True)
SEL = json.load(open(MODELS / 'seleccion_xgb.json', encoding='utf8'))['variables']   # 39 variables (notebooks/03_seleccion_xgboost.ipynb)

df = crear_variables(cargar()); df['HUELLA'] = huella(df)
if os.environ.get('CLAVE') == 'k2':   # llave de cliente mejorada (vie 4 dic, clave.py); por defecto, la huella de siempre
    from clave import clave_cliente; df['HUELLA'] = clave_cliente(df, df.HUELLA)
f = pd.to_datetime(df.FECHA); df['MI'] = (f.dt.year * 12 + f.dt.month); df['MI'] -= df.MI.min()
NUMS = [c for c in df.columns if c not in CAT + ['ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'HUELLA', 'MES', 'MI']]


# ---------- variables adicionales ----------
def add_rank_mes(d, cols):
    """Percentil de la variable dentro de su mes: quita la deriva de nivel entre meses."""
    for c in cols:
        d[f'RK_{c}'] = d.groupby('MI')[c].rank(pct=True)
    return d


LAG_VARS = ['SALCAP_TOT_RCC', 'NROENT_TOT_RCC', 'NROENT_DIR_CONSUMO_RCC_3M', 'MTOUSO_TARJETA_RCC',
            'SALDO_CONSUMO_PROM_RCC_ULT3M', 'SOW_ENT', 'SALDO_VIGENTE', 'NROENT_USO_TARJ_RCC',
            'RATIOSALDO_RCC_3M', 'NRO_CREDITOS_ACTUAL_ENT', 'PEOR_ATRASO_RCC']


def add_historia(d, con_target):
    """Variables del mismo cliente (huella) en meses anteriores. REQUIERE PERMISO de la organización."""
    unica = ~d.duplicated(['HUELLA', 'MI'], keep=False)          # descarta huellas que chocan dentro del mes
    base = d.loc[unica, ['HUELLA', 'MI', 'TARGET'] + LAG_VARS]
    for k in (1, 2):
        prev = base.copy(); prev['MI'] += k
        prev = prev.rename(columns={c: f'L{k}_{c}' for c in ['TARGET'] + LAG_VARS})
        d = d.merge(prev, on=['HUELLA', 'MI'], how='left')
        d.loc[~unica.values, [f'L{k}_{c}' for c in ['TARGET'] + LAG_VARS]] = np.nan
    for c in LAG_VARS:
        d[f'D1_{c}'] = d[c] - d[f'L1_{c}']
        d[f'D2_{c}'] = d[f'L1_{c}'] - d[f'L2_{c}']
    d['VISTO_ANTES'] = d['L1_SALCAP_TOT_RCC'].notna().astype(int)
    d['N_APARICIONES_PREV'] = d.groupby('HUELLA').MI.rank(method='first') - 1
    d.loc[~unica.values, 'N_APARICIONES_PREV'] = np.nan
    if not con_target:
        d = d.drop(columns=['L1_TARGET', 'L2_TARGET'])
    else:
        d['TARGET_PREV_SUM'] = d[['L1_TARGET', 'L2_TARGET']].sum(axis=1, min_count=1)
    return d


# ---------- modelos ----------
def entrenar(modelo, Xa, ya, Xb, yb, params=None, cap=2000):
    params = params or {}
    if modelo == 'xgb':
        p = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist', eta=.05, max_depth=6,
                 min_child_weight=5, subsample=.8, colsample_bytree=.7, reg_lambda=5, max_cat_to_onehot=1,
                 nthread=16, seed=42, verbosity=0); p.update(params)
        da = xgb.DMatrix(Xa, ya, enable_categorical=True); db = xgb.DMatrix(Xb, yb, enable_categorical=True)
        m = xgb.train(p, da, cap, evals=[(db, 'v')], early_stopping_rounds=100, verbose_eval=False)
        return m.predict(db, iteration_range=(0, m.best_iteration + 1)), m.best_iteration + 1
    if modelo == 'lgb':
        p = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
                 bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, seed=42, num_threads=16); p.update(params)
        m = lgb.train(p, lgb.Dataset(Xa, ya), cap, valid_sets=[lgb.Dataset(Xb, yb)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        return m.predict(Xb, num_iteration=m.best_iteration), m.best_iteration
    if modelo == 'cat':
        from catboost import CatBoostClassifier
        cats = [c for c in Xa.columns if c in CAT]
        Xa = Xa.copy(); Xb = Xb.copy()
        for c in cats: Xa[c] = Xa[c].astype(object).fillna('NA').astype(str); Xb[c] = Xb[c].astype(object).fillna('NA').astype(str)
        p = dict(iterations=cap, learning_rate=.08, depth=6, l2_leaf_reg=5, eval_metric='AUC', thread_count=16,
                 random_seed=42, verbose=False, od_type='Iter', od_wait=100); p.update(params)
        m = CatBoostClassifier(**p).fit(Xa, ya, cat_features=cats, eval_set=(Xb, yb), use_best_model=True)
        return m.predict_proba(Xb)[:, 1], m.get_best_iteration() + 1
    raise ValueError(modelo)


def temporal(d, cols, modelo, params=None, cap=2000, excluir_julio=False, peso_julio=None):
    tr = d[d.SET == 'train']; y = tr.TARGET.values.astype(int); mi = tr.MI.values
    oof = pd.Series(np.nan, index=tr.index); res = {}
    for m in (1, 2, 3):                                   # 1=jun, 2=jul, 3=ago
        a = mi < m
        if excluir_julio: a &= mi != 2
        b = mi == m
        p, it = entrenar(modelo, tr.loc[a, cols], y[a], tr.loc[b, cols], y[b], params, cap)
        oof[tr.index[b]] = p; res[['jun', 'jul', 'ago'][m - 1]] = (roc_auc_score(y[b], p), it)
    return oof, res


EXPS = {}
def exp(nombre):
    def deco(fn): EXPS[nombre] = fn; return fn
    return deco

def bag(d, cols, modelo, params, seeds, cap):
    """Promedio de varias semillas en la validación temporal."""
    oofs, its = [], []
    for s in seeds:
        k = 'seed' if modelo != 'cat' else 'random_seed'
        o, r = temporal(d, cols, modelo, {**params, k: s}, cap); oofs.append(o); its.append(r)
    tr = d[d.SET == 'train']; y = tr.TARGET.values.astype(int); mi = tr.MI.values
    oof = pd.concat(oofs, axis=1).mean(axis=1); res = {}
    for m, n in ((1, 'jun'), (2, 'jul'), (3, 'ago')):
        b = mi == m; res[n] = (roc_auc_score(y[b], oof[tr.index[b]]), int(np.median([r[n][1] for r in its])))
    return oof, res


def p_xgb_optuna():
    p = json.load(open(MODELS / 'envio6_xgb_optuna_params.json', encoding='utf8'))['params']   # notebooks/04_xgboost_optuna.ipynb
    return {k: v for k, v in p.items() if k not in ('objective', 'eval_metric', 'tree_method', 'max_cat_to_onehot', 'nthread', 'verbosity')}


def p_lgb_optuna():
    f = MODELS / 'lgb_optuna_params.json'
    return json.load(open(f, encoding='utf8')) if f.exists() else {}


@exp('xgb_optuna')
def _(): return temporal(df, SEL, 'xgb', p_xgb_optuna(), cap=1500)
@exp('xgb_optuna_bag3')
def _(): return bag(df, SEL, 'xgb', p_xgb_optuna(), (42, 7, 2026), 1500)
@exp('lgb_optuna')
def _(): return temporal(df, SEL, 'lgb', p_lgb_optuna(), cap=1500)
@exp('lgb_optuna_bag3')
def _(): return bag(df, SEL, 'lgb', p_lgb_optuna(), (42, 7, 2026), 1500)
@exp('xgb_sel')
def _(): return temporal(df, SEL, 'xgb')
@exp('lgb_sel')
def _(): return temporal(df, SEL, 'lgb')
@exp('cat_sel')
def _(): return temporal(df, SEL, 'cat')
@exp('tabicl')
def _():
    """TabICL (red preentrenada): contexto = muestra estratificada de los meses anteriores."""
    import os, torch; os.environ['HF_HUB_OFFLINE'] = '1'; torch.set_num_threads(16)
    from tabicl import TabICLClassifier
    tr = df[df.SET == 'train']; y = tr.TARGET.values.astype(int); mi = tr.MI.values
    X = tr[SEL].copy()
    for c in X.columns:
        if c in CAT: X[c] = X[c].cat.codes
    X = X.astype('float32')
    oof = pd.Series(np.nan, index=tr.index); res = {}
    for m in (1, 2, 3):
        a = np.where(mi < m)[0]; b = np.where(mi == m)[0]
        ctx = np.random.RandomState(m).choice(a, min(10000, len(a)), replace=False)
        mod = TabICLClassifier(n_estimators=4, kv_cache=True, device='cpu', random_state=42).fit(X.iloc[ctx], y[ctx])
        p = np.concatenate([mod.predict_proba(X.iloc[c])[:, 1] for c in np.array_split(b, 17)])
        oof[tr.index[b]] = p; res[['jun', 'jul', 'ago'][m - 1]] = (roc_auc_score(y[b], p), 0)
        print('  tabicl', m, round(res[['jun', 'jul', 'ago'][m - 1]][0], 4), flush=True)
    return oof, res
@exp('xgb_todas')
def _(): return temporal(df, NUMS + CAT, 'xgb')
@exp('xgb_sel_rankmes')
def _():
    d = add_rank_mes(df.copy(), [c for c in SEL if c not in CAT])
    return temporal(d, SEL + [c for c in d.columns if c.startswith('RK_')], 'xgb')
@exp('xgb_sel_solo_rankmes')
def _():
    num = [c for c in SEL if c not in CAT]; d = add_rank_mes(df.copy(), num)
    return temporal(d, [f'RK_{c}' for c in num] + [c for c in SEL if c in CAT], 'xgb')
@exp('xgb_sel_sinjulio')
def _(): return temporal(df, SEL, 'xgb', excluir_julio=True)
@exp('xgb_hist_sin_target')       # REQUIERE PERMISO
def _():
    d = add_historia(df.copy(), con_target=False)
    extra = [c for c in d.columns if c[:3] in ('L1_', 'L2_', 'D1_', 'D2_')] + ['VISTO_ANTES', 'N_APARICIONES_PREV']
    return temporal(d, SEL + extra, 'xgb')
@exp('xgb_hist_con_target')       # REQUIERE PERMISO
def _():
    d = add_historia(df.copy(), con_target=True)
    extra = [c for c in d.columns if c[:3] in ('L1_', 'L2_', 'D1_', 'D2_')] + ['VISTO_ANTES', 'N_APARICIONES_PREV', 'TARGET_PREV_SUM']
    return temporal(d, SEL + extra, 'xgb')


if __name__ == '__main__':
    pedidos = sys.argv[1:] or list(EXPS)
    rf = OUT / 'resultados.csv'
    prev = pd.read_csv(rf) if rf.exists() else pd.DataFrame()
    for n in pedidos:
        t = time.time(); oof, r = EXPS[n]()
        fila = dict(exp=n, media=np.mean([v[0] for v in r.values()]), **{k: v[0] for k, v in r.items()},
                    **{f'it_{k}': v[1] for k, v in r.items()}, seg=round(time.time() - t))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()}), flush=True)
        oof.rename('p').to_frame().to_parquet(OUT / f'oof_{n}.parquet')
        prev = pd.concat([prev[prev.get('exp', pd.Series(dtype=str)) != n] if len(prev) else prev, pd.DataFrame([fila])])
        prev.to_csv(rf, index=False)
