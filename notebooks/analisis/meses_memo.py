"""¿Memorizar clientes vale más con más meses de entrenamiento? Septiembre se predice entrenando con 4 meses (mayo-agosto),
agosto con 3, julio con 2 y junio con 1. Aquí se FIJA el mes evaluado y se cambia cuántos meses (los más recientes) entran
al entrenamiento. Si la ventaja de los memorizadores (LGB de 127 y 511 hojas) crece con los meses, la mezcla de septiembre
debería memorizar más que la óptima de agosto (envio17), no menos (envio19 y envio20 bajaron en el público).
Componentes como en multimes.py (3 semillas): xgb (Optuna, 300 rondas), prof (63 hojas, 300), l127 (400), l511 (250).
El fold julio <- mayo+junio ya está en experimentos/oofM_*_jul_rec.parquet (misma configuración) y se reutiliza.
Uso (desde la raíz): python analisis/meses_memo.py
Salida: experimentos/oofT_<componente>_<evaluado>_<meses>.parquet y una tabla."""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, Y = L.filas_julio('rec'); COLS = E.SEL + D1COLS; SEM = (42, 7, 2026)
mi = tr.loc[idx, 'MI'].values
EV = {'ago': (tr.index[tr.MI == 3], tr.TARGET), 'jul': (tr.index[(tr.MI == 2) & (tr.ORIG == 'reconstruido')], tr.YL)}
NOM = {0: 'may', 1: 'jun', 2: 'jul'}
FOLDS = [('jul', (1,)), ('jul', (0, 1)), ('ago', (2,)), ('ago', (1, 2)), ('ago', (0, 1, 2)), ('ago', (1,)), ('ago', (0, 1))]
K = ['xgb', 'prof', 'l127', 'l511']
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values


def nombre(ev, meses):
    return '%s_%s' % (ev, '-'.join(NOM[m] for m in meses))


def entrenar(ev_n, meses):
    import xgboost as xgb, lightgbm as lgb
    PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0}
    PL = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
    LGB = {'prof': (dict(num_leaves=63, min_child_samples=100), 300), 'l127': (dict(num_leaves=127, min_child_samples=60), 400),
           'l511': (dict(num_leaves=511, min_child_samples=40), 250)}
    a = idx[np.isin(mi, meses)]; ev, Yv = EV[ev_n]
    ya = Y[a].astype(int).values; Xa, Xe = tr.loc[a, COLS], tr.loc[ev, COLS]; t0 = time.time(); P = {}
    da = xgb.DMatrix(Xa, ya, enable_categorical=True); de = xgb.DMatrix(Xe, enable_categorical=True)
    P['xgb'] = np.mean([xgb.train({**PX, 'seed': s}, da, 300).predict(de) for s in SEM], axis=0)
    for n, (pm, r) in LGB.items():
        P[n] = np.mean([lgb.train({**PL, **pm, 'seed': s}, lgb.Dataset(Xa, ya), r).predict(Xe) for s in SEM], axis=0)
    for n, p in P.items():
        pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofT_{n}_{nombre(ev_n, meses)}.parquet')
    print('  %-16s %6d filas de entrenamiento, %4.0f s' % (nombre(ev_n, meses), len(a), time.time() - t0), flush=True)


def cargar(ev_n, meses):
    if ev_n == 'jul' and tuple(meses) == (0, 1):
        return {k: pd.read_parquet(E.OUT / f'oofM_{k}_jul_rec.parquet').p.values for k in K}
    return {k: pd.read_parquet(E.OUT / f'oofT_{k}_{nombre(ev_n, meses)}.parquet').p.values for k in K}


if __name__ == '__main__':
    for ev_n, meses in FOLDS:
        if ev_n == 'jul' and tuple(meses) == (0, 1): continue
        if not (E.OUT / f'oofT_l511_{nombre(ev_n, meses)}.parquet').exists(): entrenar(ev_n, meses)
    print('\nAUC por componente y ventaja sobre xgb; "memo" = promedio de rangos l127 + l511; a* = peso de memo óptimo '
          'en (1-a)*xgb + a*memo y lo que gana sobre xgb solo')
    print('%-16s %5s  %7s %7s %7s %7s   %8s %8s %8s   %5s %8s' % ('fold', 'meses', 'xgb', 'prof', 'l127', 'l511', 'prof-x', 'l127-x', 'l511-x', 'a*', 'gana'))
    for ev_n, meses in FOLDS:
        ev, Yv = EV[ev_n]; yv = Yv[ev].astype(int).values; P = cargar(ev_n, meses)
        A = {k: roc_auc_score(yv, P[k]) for k in K}
        memo = (rk(P['l127']) + rk(P['l511'])) / 2; x = rk(P['xgb'])
        g = [(a, roc_auc_score(yv, (1 - a) * x + a * memo)) for a in np.linspace(0, 1, 11)]
        a_, best = max(g, key=lambda t: t[1])
        print('%-16s %5d  %.4f %.4f %.4f %.4f   %+.4f  %+.4f  %+.4f   %5.1f %+.5f' % (
            nombre(ev_n, meses), len(meses), A['xgb'], A['prof'], A['l127'], A['l511'], A['prof'] - A['xgb'],
            A['l127'] - A['xgb'], A['l511'] - A['xgb'], a_, best - A['xgb']))
