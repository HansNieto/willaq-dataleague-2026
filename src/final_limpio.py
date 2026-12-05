"""Modelos finales con el TARGET de julio corregido (variante 'rec' de exp_limpio.py) -> predicción de septiembre.
Entrenamiento: mayo + junio + julio (solo filas reconstruidas, etiqueta = desembolsa en agosto) + agosto.
Rondas = promedio de los folds honestos (jun y ago, en limpio_resultados.csv) x 1.15. 3 semillas por modelo.
Uso: python final_limpio.py <variante> <modelo> ...   variante: rec | sin_julio ; modelo: xgb_optuna lgb_optuna lgb_prof lgb127 cat_sel tabicl (+ _d1 = con deltas de historia.py)
  + _fs al final (p. ej. lgb_prof_d1_fs, cat_todas_d1_fs) = además las variables de salida.py (nuevo, psale), que se calculan
  una sola vez con todas las filas de mayo-agosto (psale fuera de grupo por cliente) y se predicen en septiembre.
  + _fsd2 = _fs + los deltas a 2 meses de historia.agregar_d2 (D2_<var> = t − t−2), p. ej. cat_todas_d1_fsd2.
  + _fsd2t = _fsd2 + las 22 variables de fuera de SEL que ya usa cat_todas (sin el reloj ANTIGUEDAD_PRIMER_DESEM_ENT);
  solo LGB y XGB, p. ej. lgb127_d1_fsd2t (vie 4 dic, analisis/fe_todas_ago.py).
Salida: experimentos/testL_<variante>_<modelo>.parquet  (ID_REGISTRO, p)
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
import experimentos as E
import exp_limpio as L

VAR = sys.argv[1]
idx, Y = L.filas_julio(VAR)
if os.environ.get('SIN_MARCADAS') == '1':   # sin las filas de la regla del ingreso (vie 4 dic, analisis/clave_ago.py SIN_MARCADAS=1)
    from clave import clave_cliente, marca_ingreso
    from features import huella
    _n1, _n2 = marca_ingreso(E.df, clave_cliente(E.df, huella(E.df)))
    _fuera = (_n1 | _n2).reindex(idx).values
    print('SIN_MARCADAS: se sacan %d filas de entrenamiento (TARGET %.3f)' % (_fuera.sum(), Y[idx][_fuera].mean()), flush=True)
    idx = idx[~_fuera]
tr = L.tr.loc[idx]; y = Y[idx].astype(int).values
te = L.DF[L.DF.SET == 'test']
from historia import D1COLS
COLS = E.SEL  # se cambia a E.SEL + D1COLS con los modelos *_d1
EXTRA_FS = []  # salida.NUEVAS con los modelos *_fs; además historia.D2COLS con los *_fsd2
QUITAR = set(open(os.environ['QUITAR'], encoding='utf-8').read().split()) if os.environ.get('QUITAR') else set()   # QUITAR=archivo con variables a sacar (vie 4 dic, analisis/podar_ago.py)
if any(n.endswith(('_fs', '_fsd2', '_fsd2t')) for n in sys.argv[2:]):
    import salida
    _d = pd.concat([L.tr, te])
    salida.agrega(_d, E.SEL + D1COLS, L.tr.index[L.tr.SALE1.notna()], L.tr.index[L.tr.SALE1.isna()].append(te.index))
    tr = tr.join(_d[salida.NUEVAS]); te = te.join(_d[salida.NUEVAS])
    print('variables de salida listas: psale media entrenamiento %.4f, septiembre %.4f; nuevo en septiembre %.4f' % (
        tr.psale.mean(), te.psale.mean(), te.nuevo.mean()), flush=True)
if any(n.endswith(('_fsd2', '_fsd2t')) for n in sys.argv[2:]):   # deltas a 2 meses (t − t−2), vie 4 dic: analisis/fe_d2_ago.py
    from historia import D2COLS, agregar_d2
    _d2 = agregar_d2(L.DF)[D2COLS]
    tr = tr.join(_d2.loc[tr.index]); te = te.join(_d2.loc[te.index])
    print('deltas a 2 meses listos: no nulos en entrenamiento %.3f, septiembre %.3f' % (
        tr[D2COLS[0]].notna().mean(), te[D2COLS[0]].notna().mean()), flush=True)
D1X = []   # D1X=1: + 14 deltas de las demás variables numéricas en los modelos _fsd2t (vie 4 dic; analisis/clave_ago.py D1X=1, analisis/finales_70.py)
if os.environ.get('D1X') == '1':
    from historia import LAG_VARS
    _dd = E.df; _u = ~_dd.duplicated(['HUELLA', 'MI'], keep=False)
    _reloj = ['ANTIGÜEDAD_SF', 'EDAD', 'ANTIGUEDAD_PRIMER_DESEM_ENT', 'MESES_VIG_CREORI_MIN', 'INGRESO']
    _cand = [c for c in E.NUMS if c not in LAG_VARS and c not in _reloj]
    _p = _dd.loc[_u, ['HUELLA', 'MI'] + _cand].copy(); _p['MI'] += 1
    _m = _dd[['HUELLA', 'MI']].reset_index().merge(_p, on=['HUELLA', 'MI'], how='left').set_index('index').loc[_dd.index]
    _X = pd.DataFrame(index=_dd.index)
    for c in _cand:
        v = (_dd[c] - _m[c]).where(_u)
        if (v.groupby(_dd.MI).median().loc[1:4].abs() > 1e-9).any(): continue   # fuera las que parecen reloj
        _X['D1X_' + c] = v
    D1X = list(_X.columns)
    tr = tr.join(_X.loc[tr.index]); te = te.join(_X.loc[te.index])
    print('D1X: %d deltas nuevos; no nulos en entrenamiento %.3f, septiembre %.3f' % (
        len(D1X), tr[D1X[0]].notna().mean(), te[D1X[0]].notna().mean()), flush=True)
R = pd.read_csv(E.MODELS / 'limpio_resultados.csv')   # validación de exp_limpio.py, congelada en models/ (rondas de XGBoost)
SEEDS = tuple(int(s) for s in os.environ.get('SEMILLAS', '42,7,2026').split(','))  # p. ej. SEMILLAS=7


def vigilar_memoria(minimo_gb=4.0):
    """Corta el proceso si la RAM libre baja de minimo_gb. El 3 dic, TabICL con 40k filas de contexto llenó la RAM
    en la 2.a semilla (el modelo anterior seguía en memoria) y colgó la laptop."""
    import threading, time, psutil

    def bucle():
        menor, t0 = 1e9, time.time()
        while True:
            libre = psutil.virtual_memory().available / 2 ** 30; menor = min(menor, libre)
            if libre < minimo_gb:
                print('RAM libre < %.0f GB: se corta el proceso para no colgar la laptop' % minimo_gb, flush=True)
                os._exit(3)
            if time.time() - t0 > 60:
                print('  RAM libre mínima hasta ahora: %.1f GB' % menor, flush=True); t0 = time.time()
            time.sleep(.5)
    threading.Thread(target=bucle, daemon=True).start()


def rondas(modelo):
    if COLS is not E.SEL and (R.modelo == modelo + '_d1').any():
        modelo = modelo + '_d1'
    r = R[(R.modelo == modelo) & (R.variante == 'rec')].iloc[0]
    return int(np.mean([r.it_jun, r.it_ago]) * 1.15)


def xgb_optuna():
    n = int(os.environ['N_XGB']) if os.environ.get('N_XGB') else rondas('xgb')   # N_XGB: rondas fijas (vie 4 dic, analisis/arboles_mezcla.py)
    P = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist',
                             'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    da = xgb.DMatrix(tr[COLS], y, enable_categorical=True); dt = xgb.DMatrix(te[COLS], enable_categorical=True)
    print('xgb rondas', n, flush=True)
    return np.mean([xgb.train({**P, 'seed': s}, da, n).predict(dt) for s in SEEDS], axis=0)


def lgb_optuna():
    n = rondas('lgb'); P = {'objective': 'binary', 'verbose': -1, 'num_threads': 16, **E.p_lgb_optuna()}
    print('lgb rondas', n, flush=True)
    return np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr[COLS], y), n).predict(te[COLS]) for s in SEEDS], axis=0)


def lgb_prof():
    """LGB 'profundo' (63 hojas, mcs 100). En agosto honesto con deltas: 200 árboles 0.7234, 400 0.7232, 1000 0.7197.
    Se usan 350 (300 x 1.15, más datos en el final)."""
    # PROF_LR / PROF_HOJAS / PROF_MCS / PROF_FF: otra configuración (vie 4 dic, 5 pm, analisis/tune_lgb65.py); sin ellas, la de siempre
    P = dict(objective='binary', learning_rate=float(os.environ.get('PROF_LR', '.05')), num_leaves=int(os.environ.get('PROF_HOJAS', '63')),
             min_child_samples=int(os.environ.get('PROF_MCS', '100')), feature_fraction=float(os.environ.get('PROF_FF', '.7')),
             bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
    n = int(os.environ.get('N_PROF', '350'))   # N_PROF: otras rondas (vie 4 dic, analisis/arboles_mezcla.py)
    print('lgb_prof rondas', n, flush=True)
    return np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr[COLS], y), n).predict(te[COLS]) for s in SEEDS], axis=0)


def lgb127():
    """LGB de 127 hojas (mcs 60). Solo 0.7221 en agosto honesto con deltas, pero suma a la mezcla (+0.0004 en las
    dos mitades de clientes, analisis/pesos3.py): memoriza más que lgb_prof. 400 árboles en agosto -> 460 en el
    final (x1.15). 5 semillas porque pesa 40% en la mezcla."""
    P = dict(objective='binary', learning_rate=.05, num_leaves=127, min_child_samples=60, feature_fraction=.7,
             bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
    n = int(os.environ.get('N_L127', '460'))   # N_L127: otras rondas (vie 4 dic, analisis/arboles_mezcla.py)
    print('lgb127 rondas', n, flush=True)
    return np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr[COLS], y), n).predict(te[COLS])
                    for s in dict.fromkeys(SEEDS + (1, 99))], axis=0)


def lgb511():
    """LGB de 511 hojas (mcs 40), aún más memorizador. Solo 0.7187 en agosto honesto (250 árboles), pero junto al de
    127 hojas suma +0.0001-0.0002 a la mezcla (analisis/busca_memo.py). 250 -> 290 árboles en el final (x1.15)."""
    P = dict(objective='binary', learning_rate=.05, num_leaves=511, min_child_samples=40, feature_fraction=.7,
             bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
    print('lgb511 rondas 290, semillas', len(SEEDS), flush=True)
    return np.mean([lgb.train({**P, 'seed': s}, lgb.Dataset(tr[COLS], y), 290).predict(te[COLS]) for s in SEEDS], axis=0)


def cat_sel():
    from catboost import CatBoostClassifier
    n = rondas('cat'); cats = [c for c in E.SEL if c in E.CAT]
    Xa, Xt = tr[COLS].copy(), te[COLS].copy()
    for c in cats:
        Xa[c] = Xa[c].astype(object).fillna('NA').astype(str); Xt[c] = Xt[c].astype(object).fillna('NA').astype(str)
    print('cat rondas', n, flush=True)
    return np.mean([CatBoostClassifier(iterations=n, learning_rate=.08, depth=6, l2_leaf_reg=5, thread_count=16,
                                       random_seed=s, verbose=False).fit(Xa, y, cat_features=cats).predict_proba(Xt)[:, 1]
                    for s in SEEDS], axis=0)


def cat_aj():
    """CatBoost ajustado en agosto honesto (analisis/tune_ago.py cat, 3 dic noche). Se eligió con la mitad h0 de los
    clientes de agosto; en la mitad h1, que no se usó, pasa de 0.7198 a 0.7211 solo, y en la mezcla de envio17 suma
    +0.00014 (analisis/cat_ajustado.py). Parámetros fijos aquí (copiados de experimentos/tune_cat_mejor.json) para que
    la receta no cambie si se vuelve a correr el ajuste. 1340 iteraciones en agosto -> x1.15 en el final (más datos)."""
    return _cat_ajustado(COLS)


def cat_todas():
    """cat_aj con TODAS las variables: SEL + las 22 de fuera (sin el reloj ANTIGUEDAD_PRIMER_DESEM_ENT) + 16 deltas = 77.
    En agosto honesto, solo 0.7237 (cat_aj 0.7234); en la mezcla de envio22, +0.00014 (h0 +0.00011, h1 +0.00017;
    analisis/cat_todas.py). Usar como cat_todas_d1."""
    return _cat_ajustado(E.SEL + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT'] + D1COLS + EXTRA_FS)


def _cat_ajustado(cols):
    from catboost import CatBoostClassifier
    P = dict(depth=5, learning_rate=0.03939813188741644, l2_leaf_reg=3.5047075708368176, random_strength=4.385170256085128,
             bagging_temperature=0.19420255158612254, border_count=128, one_hot_max_size=2)
    cols = [c for c in cols if c not in QUITAR]
    n = int(1340 * 1.15); cats = [c for c in cols if c in E.CAT]
    Xa, Xt = tr[cols].copy(), te[cols].copy()
    for c in cats:
        Xa[c] = Xa[c].astype(object).fillna('NA').astype(str); Xt[c] = Xt[c].astype(object).fillna('NA').astype(str)
    print('CatBoost ajustado: %d variables, %d iteraciones, semillas %s' % (len(cols), n, SEEDS), flush=True)
    return np.mean([CatBoostClassifier(iterations=n, thread_count=16, random_seed=s, verbose=False, **P)
                    .fit(Xa, y, cat_features=cats).predict_proba(Xt)[:, 1] for s in SEEDS], axis=0)


def tabicl(ctx=2500):
    """TabICL sin deltas. ctx = filas de contexto por mes (muestra distinta por semilla). Guarda cada semilla aparte
    (testL_<var>_tabicl<ctx>_s<semilla>.parquet) para poder sumar semillas después."""
    os.environ['HF_HUB_OFFLINE'] = '1'
    import gc, torch; torch.set_num_threads(16)
    vigilar_memoria()
    from tabicl import TabICLClassifier

    def X(d):
        z = d[E.SEL].copy()
        for c in z.columns:
            if c in E.CAT: z[c] = z[c].cat.codes
        return z.astype('float32')
    Xa, Xt = X(tr), X(te); out = []
    t2 = tr.assign(_y=y)
    trozos = 17 * max(1, ctx // 2500)   # más contexto -> trozos de test más chicos (memoria de la atención)
    for s in SEEDS:   # contexto distinto por semilla
        pos = t2.reset_index(drop=True).groupby('MI', group_keys=False).apply(lambda g: g.sample(ctx, random_state=s)).index.values
        # batch_size=1: un miembro del ensamble a la vez (por defecto van los 4 juntos). Mismo resultado, menos RAM.
        m = TabICLClassifier(n_estimators=4, kv_cache=True, device='cpu', random_state=s, batch_size=1).fit(Xa.iloc[pos], y[pos])
        out.append(np.concatenate([m.predict_proba(Xt.iloc[c])[:, 1] for c in np.array_split(np.arange(len(Xt)), trozos)]))
        pd.DataFrame({'ID_REGISTRO': te.ID_REGISTRO.values, 'p': out[-1]}).to_parquet(
            E.OUT / f'testL_{VAR}_tabicl{ctx}_s{s}.parquet', index=False)
        print('tabicl', ctx, 'semilla', s, flush=True)
        del m; gc.collect()   # liberar el modelo (y su caché) antes de la siguiente semilla
    return np.mean(out, axis=0)


def tabicl_cli(n_azar=5000, n_trozos=17):
    """TabICL con contexto armado por cliente: para cada trozo de septiembre, la historia (mayo-agosto) de esos mismos
    clientes (misma huella) + n_azar filas al azar. Agosto honesto, 1 semilla (analisis/tabicl_cliente.py): 0.7153 solo,
    igual que con contexto al azar, pero distinto (spearman 0.948) y suma +0.0002 a la mezcla de envio18 con peso 1.
    ~25 min por semilla; guarda cada semilla aparte (testL_<var>_tabicl_cli_s<semilla>.parquet)."""
    os.environ['HF_HUB_OFFLINE'] = '1'
    import gc, torch; torch.set_num_threads(16)
    vigilar_memoria()
    from tabicl import TabICLClassifier

    def X(d):
        z = d[E.SEL].copy()
        for c in z.columns:
            if c in E.CAT: z[c] = z[c].cat.codes
        return z.astype('float32')
    Xa, Xt = X(tr), X(te)
    grupos = pd.Series(np.arange(len(tr))).groupby(tr.HUELLA.values).indices   # huella -> posiciones en tr
    hu_t = te.HUELLA.values; vacio = np.array([], dtype=int); out = []
    for s in SEEDS:
        rng = np.random.default_rng(s); p = np.zeros(len(te))
        for i, c in enumerate(np.array_split(rng.permutation(len(te)), n_trozos)):
            propias = np.concatenate([grupos.get(h, vacio) for h in np.unique(hu_t[c])])
            ctx = np.unique(np.concatenate([propias, rng.choice(len(tr), n_azar, replace=False)]))
            m = TabICLClassifier(n_estimators=4, kv_cache=True, device='cpu', random_state=s, batch_size=1).fit(Xa.iloc[ctx], y[ctx])
            p[c] = m.predict_proba(Xt.iloc[c])[:, 1]; del m; gc.collect()
            print('  trozo %d/%d contexto %d' % (i + 1, n_trozos, len(ctx)), flush=True)
        out.append(p)
        pd.DataFrame({'ID_REGISTRO': te.ID_REGISTRO.values, 'p': p}).to_parquet(
            E.OUT / f'testL_{VAR}_tabicl_cli_s{s}.parquet', index=False)
        print('tabicl_cli semilla', s, flush=True)
    return np.mean(out, axis=0)


def tabicl5000():
    """Más contexto rinde: agosto honesto, 1 semilla, 2500/mes 0.7108 -> 5000/mes 0.7155 (analisis/tabicl_ctx.py)."""
    return tabicl(5000)


def tabicl7500():
    """30k filas de contexto en el final (4 meses). NO cabe con el freno de 4 GB, ni con batch_size=1: la RAM libre
    baja de 22 a <4 GB en ~2.5 min (3 dic). El 10000/mes del agosto honesto (también 30k) terminó, quizá usando el disco."""
    return tabicl(7500)


def tabicl10000():
    """OJO: 40k filas de contexto en el final. La semilla 42 terminó, pero la 7 pasó de ~18 GB de RAM (freno a los 3 min)."""
    return tabicl(10000)


if __name__ == '__main__':
    for n in sys.argv[2:]:
        if n.endswith('_fsd2t'):   # + 22 variables de fuera de SEL (vie 4 dic, analisis/fe_todas_ago.py)
            base = n[:-6]; assert not base.startswith('cat_todas'), 'cat_todas ya usa esas variables'
            EXTRA_FS = salida.NUEVAS + D2COLS + [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in tr.columns] + D1X
        elif n.endswith('_fsd2'):
            base, EXTRA_FS = n[:-5], salida.NUEVAS + D2COLS
        elif n.endswith('_fs'):
            base, EXTRA_FS = n[:-3], salida.NUEVAS
        else:
            base, EXTRA_FS = n, []
        COLS = (E.SEL + D1COLS if base.endswith('_d1') else E.SEL) + EXTRA_FS
        COLS = [c for c in COLS if c not in QUITAR]
        p = globals()[base.replace('_d1', '')]()
        suf = os.environ.get('SUFIJO', '')   # p. ej. SUFIJO=_s10 para no pisar la versión de 3 semillas
        pd.DataFrame({'ID_REGISTRO': te.ID_REGISTRO.values, 'p': p}).to_parquet(E.OUT / f'testL_{VAR}_{n}{suf}.parquet', index=False)
        print('guardado', VAR, n, flush=True)
