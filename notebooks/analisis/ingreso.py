"""Clientes que NO se enlazan por huella con el mes anterior: ¿son nuevos o cambiaron su INGRESO?
Enlace relajado (sin INGRESO): demografía + (ANTIGÜEDAD_SF − mes) + EDAD (o EDAD−1) + ANTIGUEDAD_PRIMER_DESEM_ENT (o +1)."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import experimentos as E
d = E.df.copy()
un = ~d.duplicated(['HUELLA','MI'], keep=False)
prev = d.loc[un, ['HUELLA','MI']].copy(); prev['MI'] += 1; prev['VISTO'] = 1
d = d.reset_index().merge(prev, on=['HUELLA','MI'], how='left').set_index('index').loc[E.df.index]
d['VISTO'] = d.VISTO.fillna(0)
dem = d[['GENERO','NIVEL_EDUCATIVO','ESTADO_CIVIL','TIPO_VIVIENDA']].astype(object).fillna('NA').astype(str).agg('|'.join, axis=1)
d['K0'] = dem + '|' + (d['ANTIGÜEDAD_SF'] - d.MI).astype(str)
cand = d[d.VISTO == 0]                    # sin enlace por huella en t-1
prevpool = d.copy()                       # candidatos en t-1 (cualquier fila)
res = []
for de in (0, -1):
  for da in (0, 1):
    a = cand[['K0','MI','EDAD','ANTIGUEDAD_PRIMER_DESEM_ENT','INGRESO']].reset_index()
    b = prevpool[['K0','MI','EDAD','ANTIGUEDAD_PRIMER_DESEM_ENT','INGRESO']].copy()
    b['MI'] += 1; b['EDAD'] -= de; b['ANTIGUEDAD_PRIMER_DESEM_ENT'] += da
    m = a.merge(b.rename(columns={'INGRESO':'ING_PREV'}), on=['K0','MI','EDAD','ANTIGUEDAD_PRIMER_DESEM_ENT'])
    res.append(m)
m = pd.concat(res).drop_duplicates(['index','ING_PREV'])
cnt = m.groupby('index').size()
uno = cnt[cnt == 1].index                  # solo matches únicos
m = m[m['index'].isin(uno)].set_index('index')
d['ING_CAMBIO'] = np.nan
d.loc[m.index, 'ING_CAMBIO'] = (m.INGRESO != m.ING_PREV).astype(float)
d.loc[m.index, 'D_ING'] = m.INGRESO - m.ING_PREV
d['GRUPO'] = np.select([d.VISTO==1, d.ING_CAMBIO==1, d.ING_CAMBIO==0], ['enlazado huella', 'cambió INGRESO', 'enlace relajado mismo ING'], 'nuevo/sin enlace')
t = d[d.SET=='train']
print(pd.crosstab(t.GRUPO, t.MES, values=t.TARGET, aggfunc='mean').round(3))
print(pd.crosstab(d.GRUPO, d.MES).to_string())
d[['GRUPO','ING_CAMBIO','D_ING']].to_parquet(E.OUT/'ingreso_cambio.parquet')
