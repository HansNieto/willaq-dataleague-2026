"""Funciones compartidas por los notebooks 03 y 04 (Reto 1, TwoData).

- cargar(): lee entrenamiento y prueba en un solo DataFrame.
- crear_variables(df): agrega CALIF_ORD y los ratios. NO imputa ni recorta (XGBoost maneja NaN).
- huella(df): identificador aproximado de cliente entre meses (ver EDA, sección 12).
- folds_cliente(df_tr, k, seed): validación cruzada estratificada por TARGET y agrupada por cliente.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from rutas import DATA as D   # data/ del repo (o la carpeta de DATOS_DIR)
CAT = ['PEOR_CALIFICACION_RCC_ULT12M', 'GENERO', 'ESTADO_CIVIL', 'TIPO_VIVIENDA', 'NIVEL_EDUCATIVO']
NO_X = ['ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'HUELLA', 'MES']


def cargar():
    tr = pd.read_csv(D / 'entrenamiento.csv')
    te = pd.read_csv(D / 'prueba.csv')
    df = pd.concat([tr.assign(SET='train'), te.assign(SET='test')], ignore_index=True)
    df['MES'] = pd.to_datetime(df.FECHA).dt.strftime('%Y-%m')
    return df


def crear_variables(df):
    df = df.copy()
    e = 1e-6
    df['CALIF_ORD'] = df.PEOR_CALIFICACION_RCC_ULT12M.str[0].astype(float).where(lambda s: s < 8)
    df['DEUDA_INGRESO'] = df.SALCAP_TOT_RCC / (df.INGRESO + e)
    df['SALDO_ENT_INGRESO'] = df.SALDO_VIGENTE / (df.INGRESO + e)
    df['CONSUMO_INGRESO'] = df.SALDO_CONSUMO_PROM_RCC_ULT3M / (df.INGRESO + e)
    df['TARJ_INGRESO'] = df.MTOUSO_TARJETA_RCC / (df.INGRESO + e)
    df['SALDO_FUERA_ENT'] = df.SALCAP_TOT_RCC - df.SALDO_VIGENTE
    df['SALDO_SOBRE_DESEM'] = df.SALDO_VIGENTE / (df.MONTO_DESEMBOLSADO_ENT + e)
    df['CUOTAS_RESTANTES_PROP'] = df.MESES_PENDIENTES_MAX / (df.PLAZO_PROM_MESES_ENT + e)
    df['DESEM_POR_ANIO'] = df.NRO_DESEMBOLSOS_ENT_ULT60M / (df.ANTIGUEDAD_PRIMER_DESEM_ENT.clip(1, 60) / 12)
    df['TICKET_INGRESO'] = df.TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL / (df.INGRESO + e)
    df['STD6_12'] = df.SALDO_STDDEV_ENT_ULT6M / (df.SALDO_STDDEV_ENT_ULT12M + e)
    df['DEUDA_FUERA_PROP'] = (df.SALCAP_TOT_RCC - df.SALDO_VIGENTE).clip(lower=0) / (df.SALCAP_TOT_RCC + e)
    df['ENT_CONSUMO_PROP'] = df.NROENT_DIR_CONSUMO_RCC_3M / (df.NROENT_TOT_RCC + e)
    df['TARJ_POR_ENT'] = df.MTOUSO_TARJETA_RCC / (df.NROENT_USO_TARJ_RCC.replace(0, np.nan))
    df['SALDO_POR_ENT'] = df.SALCAP_TOT_RCC / (df.NROENT_TOT_RCC.replace(0, np.nan))
    for c in CAT:
        df[c] = df[c].astype('category')
    return df.replace([np.inf, -np.inf], np.nan)


def huella(df):
    f = pd.to_datetime(df.FECHA)
    mi = f.dt.year * 12 + f.dt.month
    base = df[['GENERO', 'NIVEL_EDUCATIVO', 'ESTADO_CIVIL', 'TIPO_VIVIENDA', 'INGRESO']].astype(object).fillna('NA').astype(str)
    return base.agg('|'.join, axis=1) + '|' + (df['ANTIGÜEDAD_SF'] - mi).astype(object).fillna('NA').astype(str)


def folds_cliente(tr, k=5, seed=42):
    """Devuelve un array con el número de fold (0..k-1) de cada fila de entrenamiento.
    Un mismo cliente (huella) cae siempre en el mismo fold; todos los meses se mezclan."""
    f = np.full(len(tr), -1)
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for i, (_, va) in enumerate(sgk.split(tr, tr.TARGET, groups=tr.HUELLA)):
        f[va] = i
    return f


def candidatas(df):
    return [c for c in df.columns if c not in NO_X]
