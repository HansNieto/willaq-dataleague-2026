"""Variables ligadas a la salida de la base (vie 4 dic; analisis/fe_salida*.py):
  nuevo : 1 si el cliente no estaba el mes anterior (sin deltas de historia), 0 si estaba; NaN en mayo (no hay abril).
          Separa 'cliente nuevo' de 'mayo sin historia', que las deltas faltantes mezclan.
  psale : propensión a NO estar en el corte siguiente (SALE1 de exp_limpio). Quien sale tiene ~4 veces más TARGET.
  pprep : (opcional) propensión a salir ANTES del vencimiento natural (SALE1 = 1 con MESES_PENDIENTES_MAX >= 2): esos tienen
          TARGET ~0.6 (compra de deuda / crédito nuevo); los que salen por vencimiento (pendientes = 1), ~0.32.
Las propensiones son LGB de 63 hojas sobre SEL + deltas. En las filas de entrenamiento se calculan con validación cruzada de
5 grupos por cliente (huella), para no usar la propia salida; en las filas a predecir, con el modelo entrenado en todas.
En agosto honesto (5 semillas), nuevo + psale suben LGB prof +0.0005, LGB 127 +0.0007 y XGB +0.0005, en las dos mitades de
clientes; la mezcla tipo envio28 sube +0.00043 (h0 +0.00058, h1 +0.00026)."""
import numpy as np, lightgbm as lgb
from sklearn.model_selection import GroupKFold

NUEVAS = ['nuevo', 'psale']
NUEVAS2 = NUEVAS + ['pprep']
_P = dict(objective='binary', learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8,
          bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)


def _propension(d, cols, filas, ys, destino, semillas):
    q = np.zeros(len(filas))
    for i, j in GroupKFold(5).split(filas, ys, d.loc[filas, 'HUELLA'].values):
        q[j] = np.mean([lgb.train({**_P, 'seed': s}, lgb.Dataset(d.loc[filas[i], cols], ys[i]), 300)
                        .predict(d.loc[filas[j], cols]) for s in semillas], 0)
    out = np.full(len(d), np.nan)
    out[d.index.get_indexer(filas)] = q
    out[d.index.get_indexer(destino)] = np.mean([lgb.train({**_P, 'seed': s}, lgb.Dataset(d.loc[filas, cols], ys), 300)
                                                 .predict(d.loc[destino, cols]) for s in semillas], 0)
    return out


def agrega(d, cols, filas_sale, destino, semillas=(42, 7), pprep=False):
    """Agrega 'nuevo' y 'psale' (y 'pprep' si pprep=True) a d (DataFrame con MI, HUELLA, SALE1, MESES_PENDIENTES_MAX,
    D1_SALCAP_TOT_RCC y cols). filas_sale: filas de entrenamiento con SALE1 conocido (propensiones fuera de grupo);
    destino: filas donde se predice con el modelo entrenado en todas las filas_sale."""
    d['nuevo'] = np.where(d.MI == 0, np.nan, d['D1_SALCAP_TOT_RCC'].isna().astype(float))
    d['psale'] = _propension(d, cols, filas_sale, d.loc[filas_sale, 'SALE1'].astype(int).values, destino, semillas)
    if pprep:
        ys = ((d.loc[filas_sale, 'SALE1'] == 1) & (d.loc[filas_sale, 'MESES_PENDIENTES_MAX'] >= 2)).astype(int).values
        d['pprep'] = _propension(d, cols, filas_sale, ys, destino, semillas)
    return d
