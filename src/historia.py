"""Variables de historia del cliente: cambio de cada variable respecto al mes anterior del MISMO cliente (huella).
No usan TARGET. Validado en el fold honesto de agosto (julio limpio): +0.0015 de AUC con 4 semillas (XGB y LGB).
D1_<var> = valor en t − valor en t−1 (NaN si el cliente no aparece en t−1 o su huella está duplicada en el mes).
"""
import numpy as np
import pandas as pd

LAG_VARS = ['SALCAP_TOT_RCC', 'NROENT_TOT_RCC', 'NROENT_DIR_CONSUMO_RCC_3M', 'MTOUSO_TARJETA_RCC',
            'SALDO_CONSUMO_PROM_RCC_ULT3M', 'SOW_ENT', 'SALDO_VIGENTE', 'NROENT_USO_TARJ_RCC',
            'RATIOSALDO_RCC_3M', 'NRO_CREDITOS_ACTUAL_ENT', 'PEOR_ATRASO_RCC',
            'PROM_INC_RCC_ULT60M', 'MONTO_DESEMBOLSADO_ENT', 'NRO_DESEMBOLSOS_ENT_ULT60M',
            'NRO_CUO_PAG_MIN', 'INGRESO']
# Fuera: MESES_VIG_CREORI_MIN. Su delta es un "reloj" (jun 0.97, jul 1.03, ago 1.00, sep 0.97 para casi todos):
# identifica el mes y haría que septiembre se trate como junio. Sin él, la ganancia en agosto honesto es +0.0015.
D1COLS = [f'D1_{c}' for c in LAG_VARS]


D2COLS = [f'D2_{c}' for c in LAG_VARS]


def agregar_d2(df):
    """Como agregar_deltas, pero contra t−2: D2_<var> = valor en t − valor en t−2 del mismo cliente (NaN si no estaba en t−2
    o su huella está duplicada). El 3 dic no sumaba con julio 'rec'; con julio 'completo' sí (vie 4 dic, analisis/fe_d2_ago.py)."""
    d = df.copy()
    unica = ~d.duplicated(['HUELLA', 'MI'], keep=False)
    prev = d.loc[unica, ['HUELLA', 'MI'] + LAG_VARS].copy()
    prev['MI'] += 2
    prev = prev.rename(columns={c: f'L2_{c}' for c in LAG_VARS})
    m = d[['HUELLA', 'MI']].reset_index().merge(prev, on=['HUELLA', 'MI'], how='left').set_index('index').loc[d.index]
    for c in LAG_VARS:
        d[f'D2_{c}'] = (d[c] - m[f'L2_{c}']).where(unica)
    return d


def agregar_deltas(df):
    """df con HUELLA y MI. Devuelve df (mismo índice y orden) con las columnas D1_*."""
    d = df.copy()
    unica = ~d.duplicated(['HUELLA', 'MI'], keep=False)
    prev = d.loc[unica, ['HUELLA', 'MI'] + LAG_VARS].copy()
    prev['MI'] += 1
    prev = prev.rename(columns={c: f'L1_{c}' for c in LAG_VARS})
    m = d[['HUELLA', 'MI']].reset_index().merge(prev, on=['HUELLA', 'MI'], how='left').set_index('index').loc[d.index]
    for c in LAG_VARS:
        v = d[c] - m[f'L1_{c}']
        d[f'D1_{c}'] = v.where(unica)
    return d
