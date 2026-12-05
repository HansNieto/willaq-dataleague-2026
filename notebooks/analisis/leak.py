import sys; sys.path.insert(0,'.')
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
tr=pd.read_csv('datos/entrenamiento.csv'); te=pd.read_csv('datos/prueba.csv')
print(tr.ID_REGISTRO.head(3).tolist(), te.ID_REGISTRO.head(3).tolist())
for d in (tr,te):
    d['IDN']=d.ID_REGISTRO.str.extract(r'(\d+)').astype(float)[0]
    d['POS']=np.arange(len(d))
print('rango id train',tr.IDN.min(),tr.IDN.max(),' test',te.IDN.min(),te.IDN.max())
print('fechas en orden de archivo train:', tr.FECHA.iloc[[0,1,67068,67069,len(tr)-1]].tolist())
for m,g in tr.groupby('FECHA'):
    print(m,'AUC id %.4f'%roc_auc_score(g.TARGET,g.IDN),'AUC pos %.4f'%roc_auc_score(g.TARGET,g.POS),
          'id monotono con pos', np.corrcoef(g.IDN,g.POS)[0,1].round(3))
# rangos de ID por mes
print(pd.concat([tr.assign(S='tr'),te.assign(S='te')]).groupby(['S','FECHA']).IDN.agg(['min','max']))
# duplicados exactos de features entre meses
cols=[c for c in tr.columns if c not in ('ID_REGISTRO','FECHA','TARGET','IDN','POS')]
k=pd.util.hash_pandas_object(pd.concat([tr[cols],te[cols]]).astype(str),index=False)
tr['K']=k.values[:len(tr)]; te['K']=k.values[len(tr):]
print('filas test con duplicado exacto en train: %.4f'%te.K.isin(tr.K).mean())
print('filas train duplicadas (exactas) en otro mes: %.4f'%tr.K.duplicated(keep=False).mean())
