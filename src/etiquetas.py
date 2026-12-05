"""Corrección del TARGET de julio 2025 (Reto 1, TwoData).

Hallazgo: TARGET(t) se reconstruye casi perfecto (AUC 0.999, 0 errores en mayo y junio) con las variables del
MISMO cliente (huella) en los cortes t+1 y t+2, porque las variables RCC vienen con un mes de retraso
(sobre todo el cambio de PROM_INC_RCC_ULT60M entre t+2 y t+1). En julio eso falla: el 44% de los positivos
de julio NO desembolsó en agosto, y el 97% de ellos desembolsó en septiembre (TARGET de agosto = 1).
=> El TARGET de julio = "desembolsa en agosto O en septiembre" (ventana de 2 meses), distinto al resto.

target_limpio(df) devuelve una Serie (índice de df, solo filas de entrenamiento):
  mayo, junio, agosto : TARGET original
  julio               : 'desembolsa en agosto'
     - enlazado con ago y sep : reconstrucción con el modelo 'lead' (entrenado en mayo+junio)
     - TARGET dado 0          : 0  (si no desembolsó en ago ni sep, tampoco en ago)
     - dado 1 y TARGET ago 0  : 1  (no desembolsó en sep, entonces fue en ago)
     - resto (dado 1, ambiguo): NaN -> se excluye
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

MESES_NO_X = ['ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'HUELLA', 'MES', 'MI']


def target_limpio(df, cat_cols, devolver_detalle=False):
    """df debe traer HUELLA y MI (0=may ... 4=sep), como en experimentos.py."""
    d = df.copy()
    unica = ~d.duplicated(['HUELLA', 'MI'], keep=False)
    num = [c for c in d.columns if c not in cat_cols + MESES_NO_X]
    u = d.loc[unica, ['HUELLA', 'MI', 'TARGET'] + num]

    def sig(k):
        b = u[['HUELLA', 'MI'] + num].copy(); b['MI'] -= k
        return b.rename(columns={c: f'{c}_n{k}' for c in num})

    p = u.reset_index().merge(sig(1), on=['HUELLA', 'MI']).merge(sig(2), on=['HUELLA', 'MI']).set_index('index')
    for c in num:
        p[f'D21_{c}'] = p[f'{c}_n2'] - p[f'{c}_n1']
        p[f'D10_{c}'] = p[f'{c}_n1'] - p[c]
    F = [c for c in p.columns if c.startswith(('D21_', 'D10_')) or c.endswith(('_n1', '_n2'))]
    P = dict(objective='binary', learning_rate=.05, num_leaves=31, min_child_samples=100, feature_fraction=.8,
             verbose=-1, num_threads=16, seed=0)
    a = p[p.MI.isin([0, 1])]
    m = lgb.train(P, lgb.Dataset(a[F], a.TARGET), 400)
    jl = p[p.MI == 2]
    rec = pd.Series((m.predict(jl[F]) > .5).astype(float), index=jl.index)

    tr = d[d.SET == 'train']
    y = tr.TARGET.astype(float).copy()
    jul = tr.index[tr.MI == 2]
    # TARGET de agosto del mismo cliente (solo huellas únicas en julio y agosto)
    ag = u[u.MI == 3][['HUELLA', 'TARGET']].rename(columns={'TARGET': 'T_AGO'})
    tj = tr.loc[jul, ['HUELLA', 'TARGET']].reset_index().merge(ag, on='HUELLA', how='left').set_index('index')
    tj.loc[~unica.reindex(tj.index).values, 'T_AGO'] = np.nan
    nuevo = pd.Series(np.nan, index=jul)
    nuevo[tj.TARGET == 0] = 0
    nuevo[(tj.TARGET == 1) & (tj.T_AGO == 0)] = 1
    nuevo[rec.index] = rec                                   # la reconstrucción manda donde existe
    y[jul] = nuevo
    if devolver_detalle:
        origen = pd.Series('ambiguo', index=jul)
        origen[tj.TARGET == 0] = 'dado0'
        origen[(tj.TARGET == 1) & (tj.T_AGO == 0)] = 'dado1_ago0'
        origen[rec.index] = 'reconstruido'
        return y, origen
    return y
