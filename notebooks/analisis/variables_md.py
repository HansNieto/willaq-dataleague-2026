"""Escribe VARIABLES_MODELO.md (vie 4 dic, ~4:15 pm; para justificar el modelo en la presentación): las 95 variables de los
árboles por bloque, qué es cada una (diccionario de la organización o fórmula de features.crear_variables / historia.py /
salida.py) y su importancia por permutación en agosto honesto con la regla (experimentos/podar_importancia.csv, de
analisis/podar_ago.py). Con K=<n>, marca las n que quedan en el modelo reducido (las más útiles en la mitad h0).
Correr desde la raíz:  K=50 python analisis/variables_md.py"""
import os
import pandas as pd

R = os.getcwd()
dic = pd.read_excel(os.path.join(R, 'datos', 'diccionario.xlsx'), header=None).iloc[:, 1:3].dropna()
dic = dict(zip(dic.iloc[:, 0].astype(str).str.strip(), dic.iloc[:, 1].astype(str).str.strip()))
imp = pd.read_csv(os.path.join(R, 'experimentos', 'podar_importancia.csv'), index_col=0)
K = int(os.environ.get('K', '0'))
queda = set(imp.h0.sort_values(ascending=False).index[:K]) if K else set()
RAT = {'CALIF_ORD': 'Peor calificación SBS de 12 meses como número (primer dígito de PEOR_CALIFICACION_RCC_ULT12M)',
       'DEUDA_INGRESO': 'SALCAP_TOT_RCC / INGRESO: deuda total en el sistema sobre ingreso',
       'SALDO_ENT_INGRESO': 'SALDO_VIGENTE / INGRESO: deuda en la entidad sobre ingreso',
       'CONSUMO_INGRESO': 'SALDO_CONSUMO_PROM_RCC_ULT3M / INGRESO: deuda de consumo sobre ingreso',
       'TARJ_INGRESO': 'MTOUSO_TARJETA_RCC / INGRESO: uso de tarjetas sobre ingreso',
       'SALDO_FUERA_ENT': 'SALCAP_TOT_RCC − SALDO_VIGENTE: deuda en otras entidades (S/)',
       'SALDO_SOBRE_DESEM': 'SALDO_VIGENTE / MONTO_DESEMBOLSADO_ENT: cuánto falta pagar de lo desembolsado',
       'CUOTAS_RESTANTES_PROP': 'MESES_PENDIENTES_MAX / PLAZO_PROM_MESES_ENT: parte del plazo que falta',
       'DESEM_POR_ANIO': 'NRO_DESEMBOLSOS_ENT_ULT60M por año de antigüedad en la entidad (tope 5 años)',
       'TICKET_INGRESO': 'TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL / INGRESO: tamaño típico del crédito sobre ingreso',
       'STD6_12': 'SALDO_STDDEV_ENT_ULT6M / SALDO_STDDEV_ENT_ULT12M: volatilidad reciente del saldo contra la del año',
       'DEUDA_FUERA_PROP': 'Parte de la deuda total que está en otras entidades',
       'ENT_CONSUMO_PROP': 'NROENT_DIR_CONSUMO_RCC_3M / NROENT_TOT_RCC: parte de las entidades que son de consumo',
       'TARJ_POR_ENT': 'MTOUSO_TARJETA_RCC / NROENT_USO_TARJ_RCC: uso de tarjeta por entidad',
       'SALDO_POR_ENT': 'SALCAP_TOT_RCC / NROENT_TOT_RCC: deuda por entidad'}
SAL = {'nuevo': '1 si el cliente no estaba en el corte anterior (sin historia)',
       'psale': 'Probabilidad de NO estar en el corte siguiente (LightGBM con validación cruzada por cliente; quien sale tiene ~4 veces más TARGET)'}


def que_es(v):
    if v in RAT: return RAT[v]
    if v in SAL: return SAL[v]
    if v.startswith('D1_'): return 'Cambio de %s contra el mes anterior (mismo cliente)' % v[3:]
    if v.startswith('D2_'): return 'Cambio de %s contra hace 2 meses (mismo cliente)' % v[3:]
    return dic.get(v, dic.get(v.replace('Ü', 'U'), ''))


NOM = {'ORIG': 'Originales (46)', 'RAT': 'Ratios creados (15)', 'D1': 'Deltas de 1 mes (16)', 'D2': 'Deltas de 2 meses (16)', 'SAL': 'Panel (2)'}
L = ['# Las 95 variables de los árboles', '',
     'Generado por `analisis/variables_md.py` (vie 4 dic). **Importancia** = cuánto baja el AUC de agosto honesto (con la regla '
     'del ingreso, x 10⁻⁴) si se barajan los valores de esa variable en el modelo LightGBM de 95 variables; total y por mitad '
     'de clientes (h0, h1). Valores cerca de 0 o negativos: el modelo no la necesita.' + (
         ' **Reducido** = está entre las %d más útiles según la mitad h0.' % K if K else ''), '',
     '- 47 columnas en el archivo (sin ID, FECHA ni TARGET). Se usan 46: ANTIGUEDAD_PRIMER_DESEM_ENT sube +1 cada mes para el mismo '
     'cliente (es un reloj) y restaba −0.0005.',
     '- Los deltas se calculan enlazando al cliente mes a mes con la huella (GENERO, NIVEL_EDUCATIVO, ESTADO_CIVIL, TIPO_VIVIENDA, '
     'INGRESO, ANTIGÜEDAD_SF − mes).', '']
for b in ('ORIG', 'RAT', 'D1', 'D2', 'SAL'):
    t = imp[imp.bloque == b].sort_values('total', ascending=False)
    L += ['## ' + NOM[b], '', '| Variable | Qué es | Importancia total | h0 | h1 |' + (' Reducido |' if K else ''),
          '|---|---|---:|---:|---:|' + ('---|' if K else '')]
    for v, r in t.iterrows():
        L.append('| %s | %s | %.1f | %.1f | %.1f |%s' % (v, que_es(v), 1e4 * r.total, 1e4 * r.h0, 1e4 * r.h1,
                                                       (' %s |' % ('sí' if v in queda else '—')) if K else ''))
    L.append('')
open(os.path.join(R, 'VARIABLES_MODELO.md'), 'w', encoding='utf-8').write('\n'.join(L))
print('escrito VARIABLES_MODELO.md (%d variables%s)' % (len(imp), ', %d en el reducido' % len(queda) if K else ''))
