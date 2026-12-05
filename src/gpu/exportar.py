"""Exporta los datos para correr en vast.ai (GPU): solo matrices numéricas, sin IDs ni nombres de columnas.
Correr desde la raíz del repo: python src/gpu/exportar.py
Salidas:
  gpu/datos.npz                     se sube a la máquina con GPU
  experimentos/vast_orden.parquet   ID_REGISTRO del test en el orden de sus filas (se queda en la laptop para volver a unir)
Contenido de datos.npz (todas las filas del panel, entrenamiento + prueba, en el orden de exp_limpio.DF):
  X           float32, columnas = SEL (39) + extra (22, sin ANTIGUEDAD_PRIMER_DESEM_ENT) + deltas D1 (16);
              categóricas como códigos (-1 = faltante), igual que final_limpio.tabicl
  grupo       por columna: 0 SEL, 1 extra, 2 delta
  es_cat      por columna: True si es categórica
  mi          mes (0 mayo ... 3 agosto, 4 septiembre = prueba)
  es_test     True en las filas de septiembre
  y_rec, y_completo  etiqueta de entrenamiento de cada variante de julio (exp_limpio.filas_julio); NaN = fila fuera
  half        mitad de clientes (hash de la huella) en agosto, para elegir en h0 y reportar en h1; -1 fuera de agosto"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src/
import numpy as np, pandas as pd
import experimentos as E, exp_limpio as L
from historia import D1COLS

DF, tr = L.DF, L.tr
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT']
COLS = E.SEL + EXTRA + D1COLS
grupo = np.array([0] * len(E.SEL) + [1] * len(EXTRA) + [2] * len(D1COLS), dtype=np.int8)
es_cat = np.array([c in E.CAT for c in COLS])
X = DF[COLS].copy()
for c in COLS:
    if c in E.CAT: X[c] = X[c].cat.codes
X = X.astype('float32').values

ys = {}
for v in ('rec', 'completo'):
    idx, Y = L.filas_julio(v)
    a = np.full(len(DF), np.nan, dtype='float32'); a[DF.index.get_indexer(idx)] = Y[idx].astype('float32').values
    ys['y_' + v] = a
half = np.full(len(DF), -1, dtype=np.int8)
ev = tr.index[tr.MI == 3]
half[DF.index.get_indexer(ev)] = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
es_test = (DF.SET == 'test').values
from rutas import RAIZ
(RAIZ / 'gpu').mkdir(exist_ok=True)
np.savez_compressed(RAIZ / 'gpu' / 'datos.npz', X=X, grupo=grupo, es_cat=es_cat, mi=DF.MI.values.astype(np.int8),
                    es_test=es_test, half=half, **ys)
pd.DataFrame({'ID_REGISTRO': DF.loc[es_test, 'ID_REGISTRO'].values}).to_parquet(E.OUT / 'vast_orden.parquet', index=False)
print('X', X.shape, '| filas test', es_test.sum(), '| completo', np.isfinite(ys['y_completo']).sum(),
      '| rec', np.isfinite(ys['y_rec']).sum(), '| agosto', (half >= 0).sum())
