"""Huellas de evaluación, segunda parte (vie 4 dic, ~1:18 pm). Complementa analisis/huellas_evaluacion.py:
  1. INGRESO vacío: transiciones vacío>dato, dato>vacío y vacío>vacío (el barrido solo mostraba las de >= 10 filas).
  2. Clientes que vuelven: no estaban en t−1 pero sí en t−2 (misma llave).
  3. Dentro del nivel 1 (INGRESO que cambia): TARGET según el sentido y el tamaño del cambio, y según si el cliente
     ya estaba en t−2. Si algún subgrupo tiene TARGET bajo, convendría no ponerlo arriba de todo.
Correr desde la raíz del proyecto, sin CLAVE:  python analisis/huellas_evaluacion2.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from features import cargar, huella
from clave import clave_cliente, marca_ingreso

d = cargar()
f = pd.to_datetime(d.FECHA); d['MI'] = (f.dt.year * 12 + f.dt.month); d['MI'] -= d.MI.min()
d['K'] = clave_cliente(d, huella(d))
u = ~d.duplicated(['K', 'MI'], keep=False)
n1, n2 = marca_ingreso(d, d.K)


def previo(paso, col):
    b = d.loc[u, ['K', 'MI', col]].copy(); b['MI'] += paso; b['e'] = True
    m = d[['K', 'MI']].reset_index().merge(b, on=['K', 'MI'], how='left').set_index('index').loc[d.index]
    return m[col].where(u), (m.e.fillna(False).astype(bool) & u)


i1, e1 = previo(1, 'INGRESO'); i2, e2 = previo(2, 'INGRESO')
ing = d.INGRESO


def tabla(nombre, msk):
    out = [nombre]
    for k in (1, 2, 3, 4):
        s = msk & (d.MI == k)
        out.append('MI%d n=%d' % (k, s.sum()) + ('' if k == 4 else ' y=%.3f' % d.TARGET[s].mean() if s.sum() else ' y=nan'))
    print(' | '.join(out))


print('INGRESO vacío en el mes: ' + ', '.join('MI%d %.4f' % (k, ing[d.MI == k].isna().mean()) for k in range(5)))
tabla('enlazados, base           ', e1)
tabla('INGRESO vacio>dato        ', e1 & ing.notna() & i1.isna())
tabla('INGRESO dato>vacio        ', e1 & ing.isna() & i1.notna())
tabla('INGRESO vacio>vacio       ', e1 & ing.isna() & i1.isna())
tabla('nivel1 (cambia)           ', n1)
tabla('nivel2                    ', n2)
print()
tabla('sin t-1, con t-2 (vuelven)', u & ~e1 & e2)
tabla('sin t-1, sin t-2          ', u & ~e1 & ~e2 & (d.MI >= 2))
print()
r = (ing / i1)
tabla('nivel1, sube              ', n1 & (r > 1))
tabla('nivel1, baja              ', n1 & (r < 1))
tabla('nivel1, cambio < 5%       ', n1 & ((r - 1).abs() < 0.05))
tabla('nivel1, cambio 5-25%      ', n1 & ((r - 1).abs() >= 0.05) & ((r - 1).abs() < 0.25))
tabla('nivel1, cambio >= 25%     ', n1 & ((r - 1).abs() >= 0.25))
tabla('nivel1, estaba en t-2     ', n1 & e2)
tabla('nivel1, no estaba en t-2  ', n1 & ~e2)
tabla('nivel1, ya cambió t-2>t-1 ', n1 & e2 & i2.notna() & (i2 != i1))
