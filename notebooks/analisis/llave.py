import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import experimentos as E
d = E.df.copy()
def key(cols_fijas, cols_mes):
    b = d[cols_fijas].astype(object).fillna('NA').astype(str).agg('|'.join, axis=1)
    for c in cols_mes:
        b = b + '|' + (d[c] - d.MI).astype(object).fillna('NA').astype(str)
    return b
dem = ['GENERO','NIVEL_EDUCATIVO','ESTADO_CIVIL','TIPO_VIVIENDA']
K = {'huella (con INGRESO)': d.HUELLA,
     'sin INGRESO: dem+antSF': key(dem, ['ANTIGÜEDAD_SF']),
     'sin INGRESO: dem+antSF+antENT': key(dem, ['ANTIGÜEDAD_SF','ANTIGUEDAD_PRIMER_DESEM_ENT']),
     'sin INGRESO: dem+antSF+antENT+EDAD': key(dem+['EDAD'], ['ANTIGÜEDAD_SF','ANTIGUEDAD_PRIMER_DESEM_ENT'])}
for nm, k in K.items():
    d['K'] = k.values
    uni = ~d.duplicated(['K','MI'], keep=False)
    nxt = d.loc[uni, ['K','MI']].copy(); nxt['MI'] -= 1; nxt['SIG'] = 1
    x = d[uni].merge(nxt, on=['K','MI'], how='left')
    out = []
    for m in (0,1,2,3):
        s = x[x.MI==m]
        out.append('%s: unica %.3f enlaza %.3f | tasa enl %.3f / no enl %.3f' % (['may','jun','jul','ago'][m], uni[d.MI==m].mean(),
                   s.SIG.notna().mean(), s[s.SIG.notna()].TARGET.mean(), s[s.SIG.isna()].TARGET.mean()))
    print(nm); [print('   ', o) for o in out]
# ¿cambia el INGRESO cuando hay desembolso? (enlace sin INGRESO, mayo->junio)
d['K'] = K['sin INGRESO: dem+antSF+antENT'].values
uni = ~d.duplicated(['K','MI'], keep=False)
a = d[uni & (d.MI.isin([0,1]))][['K','MI','TARGET','INGRESO']]
b = d[uni][['K','MI','INGRESO']].copy(); b['MI'] -= 1; b['MI2']=b.MI
b2 = d[uni][['K','MI','INGRESO']].copy(); b2['MI'] -= 2
x = a.merge(b.rename(columns={'INGRESO':'ING1'})[['K','MI','ING1']], on=['K','MI']).merge(b2.rename(columns={'INGRESO':'ING2'}), on=['K','MI'])
x['cambia_t1'] = x.ING1 != x.INGRESO; x['cambia_t2'] = x.ING2 != x.ING1
print('\nP(INGRESO cambia) según TARGET (may/jun):'); print(x.groupby('TARGET')[['cambia_t1','cambia_t2']].mean().round(3))
