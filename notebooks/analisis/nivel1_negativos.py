"""¿Se pueden reconocer los ~10% de negativos del nivel 1? (vie 4 dic, ~1:35 pm). Correr desde la raíz, sin CLAVE:
  python analisis/nivel1_negativos.py
Si el banco evaluó y desembolsó en el mismo mes t (TARGET(t−1) = 1), el desembolso de t+1 ya no haría falta. Se mira el TARGET
del nivel 1 según: la etiqueta del mes anterior del mismo cliente (en septiembre se conoce: es la de agosto), si en el banco
apareció un desembolso o un crédito nuevo entre t−1 y t (NRO_DESEMBOLSOS_ENT_ULT60M, NRO_CREDITOS_ACTUAL_ENT,
MESES_VIG_CREORI_MIN que vuelve a empezar), y el sentido del cambio del ingreso. También se cuentan las filas con llave repetida
en su mes (quedan fuera de la regla)."""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from features import cargar, huella
from clave import clave_cliente, marca_ingreso

d = cargar()
f = pd.to_datetime(d.FECHA); d['MI'] = (f.dt.year * 12 + f.dt.month); d['MI'] -= d.MI.min()
d['K'] = clave_cliente(d, huella(d))
n1, n2 = marca_ingreso(d, d.K)
u = ~d.duplicated(['K', 'MI'], keep=False)
V = ['TARGET', 'INGRESO', 'NRO_DESEMBOLSOS_ENT_ULT60M', 'NRO_CREDITOS_ACTUAL_ENT', 'MESES_VIG_CREORI_MIN', 'SALDO_VIGENTE']
b = d.loc[u, ['K', 'MI'] + V].copy(); b['MI'] += 1
p = d[['K', 'MI']].reset_index().merge(b, on=['K', 'MI'], how='left').set_index('index').loc[d.index]


def tabla(nombre, msk):
    out = [nombre]
    for k in (1, 2, 3, 4):
        s = msk & (d.MI == k)
        out.append('MI%d n=%3d' % (k, s.sum()) + ('' if k == 4 else (' y=%.3f' % d.TARGET[s].mean() if s.sum() else ' y= nan')))
    print(' | '.join(out))


tabla('nivel1                          ', n1)
tabla('nivel1, TARGET previo = 1       ', n1 & (p.TARGET == 1))
tabla('nivel1, TARGET previo = 0       ', n1 & (p.TARGET == 0))
tabla('nivel1, desembolso nuevo en banco', n1 & (d.NRO_DESEMBOLSOS_ENT_ULT60M > p.NRO_DESEMBOLSOS_ENT_ULT60M))
tabla('nivel1, creditos actuales suben ', n1 & (d.NRO_CREDITOS_ACTUAL_ENT > p.NRO_CREDITOS_ACTUAL_ENT))
tabla('nivel1, MESES_VIG_CREORI_MIN baja', n1 & (d.MESES_VIG_CREORI_MIN < p.MESES_VIG_CREORI_MIN))
tabla('nivel1, SALDO_VIGENTE sube      ', n1 & (d.SALDO_VIGENTE > p.SALDO_VIGENTE * 1.05))
tabla('nivel1, ingreso baja            ', n1 & (d.INGRESO < p.INGRESO))
tabla('nivel1, ingreso baja y TARGET previo=1', n1 & (d.INGRESO < p.INGRESO) & (p.TARGET == 1))
print()
tabla('todos, desembolso nuevo en banco', u & p.TARGET.notna() & (d.NRO_DESEMBOLSOS_ENT_ULT60M > p.NRO_DESEMBOLSOS_ENT_ULT60M))
tabla('todos, MESES_VIG_CREORI_MIN baja', u & p.TARGET.notna() & (d.MESES_VIG_CREORI_MIN < p.MESES_VIG_CREORI_MIN))
tabla('llave repetida en su mes         ', ~u)
