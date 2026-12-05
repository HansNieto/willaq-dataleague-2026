import sys; sys.path.insert(0,'.')
import pandas as pd, numpy as np, json
from features import cargar, crear_variables, huella, D
df=cargar(); df['HUELLA']=huella(df)
print(df.groupby(['SET','MES']).agg(n=('ID_REGISTRO','size'),tasa=('TARGET','mean')))
print('cols',df.shape[1])
sel=json.load(open(D/'procesado'/'seleccion_xgb.json',encoding='utf8'))['variables']; print('SEL',len(sel))
u=df[~df.duplicated(['HUELLA','MES'],keep=False)]
meses=sorted(u.MES.unique())
for a,b in zip(meses[:-1],meses[1:]):
    A=u[u.MES==a][['HUELLA','TARGET']]; B=u[u.MES==b][['HUELLA','TARGET']]
    m=B.merge(A,on='HUELLA',how='left',suffixes=('','_prev'))
    link=m.TARGET_prev.notna().mean()
    s=m[m.TARGET_prev.notna()]
    pers = s.groupby('TARGET_prev').TARGET.mean().to_dict() if b!='2026-09' and len(s) else {}
    nuevo = m[m.TARGET_prev.isna()].TARGET.mean()
    print(a,'->',b,'enlazados %.3f'%link,'P(t|prev)',{k:round(v,3) for k,v in pers.items()},'tasa nuevos %.3f'%nuevo if b!='2026-09' else '')
