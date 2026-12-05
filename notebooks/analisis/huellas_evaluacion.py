"""Barrido de "huellas de evaluación" (vie 4 dic, ~1:15 pm, después de envio33 = 0.729179).
La regla de envio33 usa una huella: si el INGRESO del cliente cambia de un mes a otro (número a número), el TARGET es ~0.9
(el banco actualiza el ingreso al evaluar un crédito nuevo). Aquí se busca si hay otras: para cada columna y cada cliente
enlazado con el mes anterior (llave de clave.py, única en su mes), el TARGET de las filas cuyo valor
  cambia   (los dos con dato y distintos),
  vacio>dato (antes vacío, ahora con dato),
  dato>vacio (antes con dato, ahora vacío).
Julio lleva la etiqueta original de 2 meses (inflada); mirar junio y agosto. Correr desde la raíz del proyecto, sin CLAVE:
  python analisis/huellas_evaluacion.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from features import cargar, huella
from clave import clave_cliente

d = cargar()
f = pd.to_datetime(d.FECHA); d['MI'] = (f.dt.year * 12 + f.dt.month); d['MI'] -= d.MI.min()
d['K'] = clave_cliente(d, huella(d))
u = ~d.duplicated(['K', 'MI'], keep=False)
cols = [c for c in d.columns if c not in ('ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'MI', 'K')]
prev = d.loc[u, ['K', 'MI'] + cols].copy(); prev['MI'] += 1
m = d.loc[u, ['K', 'MI', 'TARGET']].reset_index().merge(prev, on=['K', 'MI'], how='inner', suffixes=('', '_p'))
idx = m['index'].values; mi = m.MI.values; y = m.TARGET.values
print('pares enlazados por mes:', pd.Series(mi).value_counts().sort_index().to_dict())
print('TARGET base de los enlazados: ' + ', '.join('MI%d %.3f' % (k, np.nanmean(y[mi == k])) for k in (1, 2, 3)))

filas = []
for c in cols:
    a = d.loc[idx, c].values; b = m[c].values
    an, bn = pd.isna(a), pd.isna(b)
    if not pd.api.types.is_numeric_dtype(d[c]):
        dif = (~an) & (~bn) & (np.asarray(a, dtype=object).astype(str) != np.asarray(b, dtype=object).astype(str))
    else:
        a2, b2 = a.astype(float), b.astype(float)
        dif = (~an) & (~bn) & (np.abs(a2 - b2) > 1e-9 * np.maximum(1, np.abs(b2)))
    for nom, msk in (('cambia', dif), ('vacio>dato', (~an) & bn), ('dato>vacio', an & (~bn))):
        r = {'col': c, 'tipo': nom}
        for k in (1, 2, 3, 4):
            s = msk & (mi == k)
            r['n%d' % k] = int(s.sum())
            if k < 4:
                r['y%d' % k] = np.nanmean(y[s]) if s.sum() else np.nan
        r['frac3'] = r['n3'] / max(1, (mi == 3).sum())
        filas.append(r)
R = pd.DataFrame(filas)
R.to_csv('experimentos/huellas_evaluacion.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
fmt = {'y1': '{:.3f}'.format, 'y2': '{:.3f}'.format, 'y3': '{:.3f}'.format, 'frac3': '{:.4f}'.format}
raras = R[(R.frac3 < 0.10) & (R.n3 >= 10)].sort_values('y3', ascending=False)
print('\nTransiciones raras (< 10% de los pares de agosto, >= 10 filas), por TARGET de agosto:')
print(raras.head(60).to_string(index=False, formatters=fmt))
print('\nTransiciones frecuentes con TARGET de agosto >= 0.30:')
print(R[(R.frac3 >= 0.10) & (R.y3 >= 0.30)].sort_values('y3', ascending=False).to_string(index=False, formatters=fmt))
