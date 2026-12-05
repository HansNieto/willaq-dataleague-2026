"""Exporta datos para un EBM interpretable con las variables de hoy (vie 4 dic, ~4:30 pm; el usuario pide un modelo de
resultados parecidos, más interpretable, con menos variables y menos modelos). InterpretML corre en el entorno del DataFest
(sin pyarrow), así que va en npz. Las 95 variables de producción (como analisis/podar_ago.py), julio 'completo'; las
categóricas como códigos enteros (-1 = faltante). Además: marcas de la regla del ingreso (n1, n2) y mitad de cliente (h).
  experimentos/ebm2_ago.npz   : mayo-julio -> agosto honesto
  experimentos/ebm2_final.npz : mayo-agosto -> septiembre (como final_limpio.py)
Correr desde la raíz, sin CLAVE:  python analisis/ebm_datos2.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2
from clave import clave_cliente, marca_ingreso
from features import cargar, huella

assert os.environ.get('CLAVE') != 'k2'
t0 = time.time()
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
raw = [c for c in cargar().columns if c not in ('ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'ANTIGUEDAD_PRIMER_DESEM_ENT')]
RAT = [c for c in d.columns if c not in raw + ['ANTIGUEDAD_PRIMER_DESEM_ENT', 'ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'HUELLA', 'MI']]
c95 = raw + RAT + D1COLS + D2COLS + list(salida.NUEVAS)
assert len(c95) == 95
D2 = agregar_d2(L.DF)[D2COLS]
idx, Y = L.filas_julio('completo')


def X(z):
    z = z[c95].copy()
    for c in z.columns:
        if str(z[c].dtype) == 'category': z[c] = z[c].cat.codes
    return z.astype('float32').values


tipos = np.array(['nominal' if str(d[c].dtype) == 'category' else 'continuous' for c in c95[:61]] + ['continuous'] * 34)
assert tipos[c95.index('psale')] == 'continuous'
# agosto honesto
tr = L.tr.copy()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, E.SEL + D1COLS, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(tr.index[tr.MI == 3]))
tr = tr.join(D2.loc[tr.index])
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]
np.savez_compressed(E.OUT / 'ebm2_ago.npz', X_tr=X(tr.loc[a]), y_tr=Y[a].astype(int).values, X_ev=X(tr.loc[ev]),
                    y_ev=tr.TARGET[ev].astype(int).values, n1=n1.loc[ev].values.astype(float), n2=n2.loc[ev].values.astype(float),
                    h=(pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2), nombres=np.array(c95), tipos=tipos)
print('agosto listo: entrenamiento %d, evaluación %d  (%.0fs)' % (len(a), len(ev), time.time() - t0), flush=True)
# final: mayo-agosto -> septiembre
te = L.DF[L.DF.SET == 'test']
_d = pd.concat([L.tr, te])
salida.agrega(_d, E.SEL + D1COLS, L.tr.index[L.tr.SALE1.notna()], L.tr.index[L.tr.SALE1.isna()].append(te.index))
_d = _d.join(D2.loc[_d.index])
dt = d.loc[te.index]
np.savez_compressed(E.OUT / 'ebm2_final.npz', X_tr=X(_d.loc[idx]), y_tr=Y[idx].astype(int).values, X_ev=X(_d.loc[te.index]),
                    ids_ev=te.ID_REGISTRO.astype(str).values, n1=n1.loc[te.index].values.astype(float),
                    n2=n2.loc[te.index].values.astype(float), nombres=np.array(c95), tipos=tipos)
print('final listo: entrenamiento %d, septiembre %d; psale sep %.4f  (%.0fs)' % (len(idx), len(te), _d.loc[te.index, 'psale'].mean(), time.time() - t0))
