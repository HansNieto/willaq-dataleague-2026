"""Ajuste de CatBoost (nunca se ajustó) y XGBoost (sus parámetros son de antes de los deltas y de julio limpio) en agosto
honesto: mayo-julio rec -> agosto. Agosto es el fold más parecido a septiembre: con más meses de entrenamiento cambian los
modelos que ganan (analisis/meses_memo.py), y junio y julio entrenan con solo 1-2 meses.
Para no engañarnos, todo se elige con la mitad h0 de los clientes de agosto (parada temprana y comparación entre ensayos)
y se reporta la mitad h1, que no se usa para elegir nada. Antes del estudio se mide la configuración actual (referencia).
Resultado del 3 dic: CatBoost h1 0.7195 -> 0.7207 (sirve, ver analisis/cat_ajustado.py); XGB h1 −0.0001 (no sirve);
LGB h1 +0.001 contra 1 semilla, pero el prof de 10 semillas ya rinde igual y en la mezcla suma 0 (analisis/lgb_ajustado.py).
Uso (desde la raíz): python analisis/tune_ago.py cat|xgb|lgb [n_ensayos] [minutos]
Salida: experimentos/tune_<modelo>.log (Optuna) y experimentos/tune_<modelo>_mejor.json"""
import sys, os, time, json; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, optuna
from sklearn.metrics import roc_auc_score
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
import exp_limpio as L, experimentos as E
from historia import D1COLS

MOD = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 30; TO = int(sys.argv[3]) if len(sys.argv) > 3 else 60
tr = L.tr; idx, Y = L.filas_julio('rec'); COLS = E.SEL + D1COLS
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]
ya = Y[a].astype(int).values; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
Xa, Xe = tr.loc[a, COLS], tr.loc[ev, COLS]
CATS = [c for c in COLS if c in E.CAT]


def mitades(p):
    return roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])


if MOD == 'cat':
    from catboost import CatBoostClassifier, Pool
    Ca, Ce = Xa.copy(), Xe.copy()
    for c in CATS:
        Ca[c] = Ca[c].astype(object).fillna('NA').astype(str); Ce[c] = Ce[c].astype(object).fillna('NA').astype(str)
    PA = Pool(Ca, ya, cat_features=CATS); P0 = Pool(Ce[h == 0], yv[h == 0], cat_features=CATS); PE = Pool(Ce, cat_features=CATS)

    def referencia():   # configuración de cat_sel_d1 (final_limpio.py / multimes.py), 400 iteraciones fijas
        m = CatBoostClassifier(iterations=400, learning_rate=.08, depth=6, l2_leaf_reg=5, thread_count=16, random_seed=42, verbose=False)
        return mitades(m.fit(PA).predict_proba(PE)[:, 1]), 400

    def objetivo(trial):
        p = dict(depth=trial.suggest_int('depth', 5, 9), learning_rate=trial.suggest_float('learning_rate', .03, .12, log=True),
                 l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1, 30, log=True),
                 random_strength=trial.suggest_float('random_strength', .1, 10, log=True),
                 bagging_temperature=trial.suggest_float('bagging_temperature', 0, 2),
                 border_count=trial.suggest_categorical('border_count', [128, 254]),
                 one_hot_max_size=trial.suggest_categorical('one_hot_max_size', [2, 10]))
        m = CatBoostClassifier(iterations=4000, eval_metric='AUC', od_type='Iter', od_wait=200, use_best_model=True,
                               thread_count=16, random_seed=42, verbose=False, **p).fit(PA, eval_set=P0)
        a0, a1 = mitades(m.predict_proba(PE)[:, 1])
        trial.set_user_attr('h1', a1); trial.set_user_attr('its', int(m.get_best_iteration()) + 1)
        return a0
elif MOD == 'lgb':
    # optuna_honesto.py ya ajustó LGB, pero con junio pesando 1/3: junio entrena con 1 mes y castiga a los árboles
    # profundos (analisis/meses_memo.py). Aquí solo agosto, como CatBoost y XGB.
    import lightgbm as lgb
    BASE = dict(objective='binary', metric='auc', verbose=-1, num_threads=16, seed=42, bagging_freq=1)
    PROF = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7,
                bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16, seed=42)

    def referencia():   # lgb_prof (63 hojas, 300 rondas); se imprime también lgb127 (127 hojas, mcs 60, 400 rondas)
        r127 = mitades(lgb.train({**PROF, 'num_leaves': 127, 'min_child_samples': 60}, lgb.Dataset(Xa, ya), 400).predict(Xe))
        print('lgb127 referencia: h0 %.5f  h1 %.5f' % r127, flush=True)
        return mitades(lgb.train(PROF, lgb.Dataset(Xa, ya), 300).predict(Xe)), 300

    def objetivo(trial):
        p = dict(learning_rate=trial.suggest_float('learning_rate', .02, .08, log=True),
                 num_leaves=trial.suggest_int('num_leaves', 31, 511, log=True),
                 min_child_samples=trial.suggest_int('min_child_samples', 10, 400, log=True),
                 feature_fraction=trial.suggest_float('feature_fraction', .3, 1.0),
                 bagging_fraction=trial.suggest_float('bagging_fraction', .5, 1.0),
                 lambda_l2=trial.suggest_float('lambda_l2', .1, 50, log=True),
                 lambda_l1=trial.suggest_float('lambda_l1', 1e-3, 10, log=True),
                 cat_smooth=trial.suggest_float('cat_smooth', 1, 100, log=True),
                 path_smooth=trial.suggest_float('path_smooth', 0, 20))
        mb = trial.suggest_categorical('max_bin', [63, 127, 255])
        DA = lgb.Dataset(Xa, ya, params={'max_bin': mb}); D0 = lgb.Dataset(Xe[h == 0], yv[h == 0], reference=DA)
        m = lgb.train({**BASE, **p, 'max_bin': mb}, DA, 4000, valid_sets=[D0], callbacks=[lgb.early_stopping(200, verbose=False)])
        a0, a1 = mitades(m.predict(Xe, num_iteration=m.best_iteration))
        trial.set_user_attr('h1', a1); trial.set_user_attr('its', int(m.best_iteration))
        return a0
else:
    import xgboost as xgb
    DA = xgb.DMatrix(Xa, ya, enable_categorical=True); DE = xgb.DMatrix(Xe, enable_categorical=True)
    D0 = xgb.DMatrix(Xe[h == 0], yv[h == 0], enable_categorical=True)
    BASE = dict(objective='binary:logistic', tree_method='hist', max_cat_to_onehot=1, nthread=16, verbosity=0, seed=42)

    def referencia():   # configuración de xgb_optuna_d1 (Optuna viejo, 39 variables), 300 rondas como en multimes.py
        return mitades(xgb.train({**E.p_xgb_optuna(), **BASE}, DA, 300).predict(DE)), 300

    def objetivo(trial):
        p = dict(eta=trial.suggest_float('eta', .02, .1, log=True), max_depth=trial.suggest_int('max_depth', 3, 10),
                 min_child_weight=trial.suggest_float('min_child_weight', 1, 300, log=True),
                 subsample=trial.suggest_float('subsample', .5, 1.0), colsample_bytree=trial.suggest_float('colsample_bytree', .4, 1.0),
                 colsample_bynode=trial.suggest_float('colsample_bynode', .4, 1.0), gamma=trial.suggest_float('gamma', 0, 5),
                 reg_lambda=trial.suggest_float('reg_lambda', 1e-2, 50, log=True), reg_alpha=trial.suggest_float('reg_alpha', 1e-3, 20, log=True),
                 max_bin=trial.suggest_categorical('max_bin', [64, 128, 256]))
        m = xgb.train({**BASE, **p, 'eval_metric': 'auc'}, DA, 4000, evals=[(D0, 'h0')], early_stopping_rounds=200, verbose_eval=False)
        a0, a1 = mitades(m.predict(DE, iteration_range=(0, m.best_iteration + 1)))
        trial.set_user_attr('h1', a1); trial.set_user_attr('its', int(m.best_iteration) + 1)
        return a0

t = time.time(); (r0, r1), rits = referencia()
print('%s referencia (config. actual, %d its): h0 %.5f  h1 %.5f  (%.0f s)' % (MOD, rits, r0, r1, time.time() - t), flush=True)
log = str(E.OUT / f'tune_{MOD}.log')
st = JournalStorage(JournalFileBackend(log, lock_obj=JournalFileOpenLock(log)))
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(study_name=f'{MOD}_ago', storage=st, load_if_exists=True, direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=8))
study.optimize(objetivo, n_trials=NT, timeout=TO * 60,
               callbacks=[lambda s, tr_: print('  ensayo %2d  h0 %.5f  h1 %.5f  its %4d  %4.0f s' % (
                   tr_.number, tr_.value, tr_.user_attrs['h1'], tr_.user_attrs['its'], time.time() - t), flush=True)])
ok = [x for x in study.trials if x.value is not None]
b = max(ok, key=lambda x: x.value)
print('\nmejor por h0: ensayo %d  h0 %.5f (%+.5f)  h1 %.5f (%+.5f vs referencia)  its %d' % (
    b.number, b.value, b.value - r0, b.user_attrs['h1'], b.user_attrs['h1'] - r1, b.user_attrs['its']))
print(b.params)
top = sorted(ok, key=lambda x: -x.value)[:5]
print('top 5 por h0 -> h1:', ' '.join('%.5f->%.5f' % (x.value, x.user_attrs['h1']) for x in top))
json.dump(dict(params=b.params, its=b.user_attrs['its'], h0=b.value, h1=b.user_attrs['h1'], ref_h0=r0, ref_h1=r1),
          open(E.OUT / f'tune_{MOD}_mejor.json', 'w'), indent=1)
