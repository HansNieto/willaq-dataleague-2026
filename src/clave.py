"""Llave de cliente mejorada (vie 4 dic, ~12:45 pm). Se activa con CLAVE=k2 (experimentos.py reemplaza HUELLA por esta llave).

La huella (GENERO, NIVEL_EDUCATIVO, ESTADO_CIVIL, TIPO_VIVIENDA, INGRESO, ANTIGÜEDAD_SF − mes) choca en el 2% de las filas de
cada mes y se rompe si cambia el ingreso o el estado civil. Las variables "de toda la historia" del banco (MONTO_DESEMBOLSADO_ENT,
TASA_MIN_ENT, TASA_MAX_ENT, PLAZO_PROM_MESES_ENT, TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL, NRO_PRODUCTOS_ENT_ULTTOTAL) no cambian
entre meses en los clientes enlazados (solo 41 de 228 mil pares tienen un desembolso nuevo en el banco), así que sirven de llave.
K2 = GENERO + (ANTIGÜEDAD_SF − mes) + esas 6 variables: choca en el 0.36% de las filas y enlaza ~1.4 puntos más que la huella.
Las filas que la huella da por "salidas" pero K2 enlaza (1.9%) tienen TARGET 0.17, como las que se quedan (las salidas de
verdad: 0.56). Las que la huella da por "nuevas" pero K2 enlaza tienen TARGET 0.27 (enlazadas 0.19, nuevas de verdad 0.21).

La llave final une los enlaces mes a mes de las dos (huella única en su mes ∪ K2 única en su mes) con union-find; cada
componente es un cliente. Si un componente queda con dos filas en el mismo mes, esas filas cuentan como "huella duplicada"
y los cálculos de historia las dejan fuera, como hoy."""
import numpy as np, pandas as pd

ESTATICAS = ['MONTO_DESEMBOLSADO_ENT', 'TASA_MIN_ENT', 'TASA_MAX_ENT', 'PLAZO_PROM_MESES_ENT',
             'TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL', 'NRO_PRODUCTOS_ENT_ULTTOTAL']


def _k2(d, mi):
    sf0 = (d['ANTIGÜEDAD_SF'] - mi).round(4)
    x = pd.concat([d['GENERO'].astype(str), sf0.astype(str)] + [d[c].astype(str) for c in ESTATICAS], axis=1)
    return pd.util.hash_pandas_object(x, index=False).values


def clave_cliente(d, huella):
    """d: DataFrame con FECHA y las columnas de la llave; huella: Series con la huella original. Devuelve una Series de str."""
    f = pd.to_datetime(d.FECHA); mi = (f.dt.year * 12 + f.dt.month).values; mi = mi - mi.min()
    n = len(d); padre = np.arange(n)

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]; i = padre[i]
        return i

    for llave in (np.asarray(huella), _k2(d, mi)):
        t = pd.DataFrame({'k': llave, 'mi': mi, 'pos': np.arange(n)})
        t = t[~t.duplicated(['k', 'mi'], keep=False)]
        sig = t.assign(mi=t.mi - 1).rename(columns={'pos': 'pos_sig'})
        par = t.merge(sig, on=['k', 'mi'])
        for a, b in zip(par.pos.values, par.pos_sig.values):
            ra, rb = raiz(a), raiz(b)
            if ra != rb:
                padre[max(ra, rb)] = min(ra, rb)
    r = np.array([raiz(i) for i in range(n)])
    return pd.Series(['C%d' % x for x in r], index=d.index)


def marca_ingreso(d, clave):
    """Regla del ingreso actualizado (vie 4 dic, ~12:40 pm; analisis/regla_ingreso_ago.py). d: DataFrame con FECHA e INGRESO;
    clave: llave de cliente (clave_cliente). Devuelve dos Series booleanas con el índice de d:
      nivel1: el cliente (llave única en su mes) estaba el mes anterior y su INGRESO cambió (los dos no nulos).
              TARGET 0.908 en junio, 0.922 en julio, 0.883 en agosto (resto ~0.19); ~150 filas por mes, 162 en septiembre.
              El 86-94% de ellos sale del panel al mes siguiente: el banco actualiza el ingreso al evaluar un crédito nuevo y
              desembolsa al mes siguiente. Su TARGET del mes anterior es ~0.2, como el resto: no es el eco de un desembolso pasado.
      nivel2: el INGRESO cambió entre t−2 y t−1 y no entre t−1 y t (TARGET ~0.7; 8-20 filas por mes).
    La huella de siempre incluye el INGRESO, así que esos clientes perdían el enlace y quedaban como 'nuevos'."""
    f = pd.to_datetime(d.FECHA); mi = (f.dt.year * 12 + f.dt.month).values; mi = mi - mi.min()
    t = pd.DataFrame({'k': np.asarray(clave), 'mi': mi, 'ing': d.INGRESO.values}, index=d.index)
    u = ~t.duplicated(['k', 'mi'], keep=False)

    def previo(paso):
        b = t[u].copy(); b['mi'] += paso
        m = t[['k', 'mi']].reset_index().merge(b[['k', 'mi', 'ing']], on=['k', 'mi'], how='left').set_index('index').loc[t.index]
        esta = t[['k', 'mi']].reset_index().merge(b[['k', 'mi']].assign(e=True), on=['k', 'mi'], how='left').set_index('index').loc[t.index].e.fillna(False).astype(bool)
        return m.ing.where(u), esta & u

    i1, e1 = previo(1); i2, e2 = previo(2)
    ing = t.ing
    nivel1 = e1 & ing.notna() & i1.notna() & (ing != i1)
    nivel2 = e1 & e2 & ing.notna() & i1.notna() & i2.notna() & (ing == i1) & (i1 != i2)
    return nivel1, nivel2
