"""Exporta los datos para EBM. InterpretML corre en el entorno del DataFest, que no tiene pyarrow, así que se pasan
como npz. Variables: SEL + deltas (D1); las categóricas van como códigos enteros (-1 = faltante).
  experimentos/ebm_ago.npz   : entrenamiento mayo-julio (julio = filas reconstruidas) -> agosto honesto
  experimentos/ebm_final.npz : entrenamiento mayo-agosto (como final_limpio.py) -> septiembre
Correr desde la raíz del proyecto con .venv/Scripts/python.exe."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import exp_limpio as L, experimentos as E
from historia import D1COLS

cols = E.SEL + D1COLS
tr = L.tr; idx, y = L.filas_julio('rec'); te = L.DF[L.DF.SET == 'test']


def X(d):
    z = d[cols].copy()
    for c in z.columns:
        if c in E.CAT: z[c] = z[c].cat.codes
    return z.astype('float32').values


comun = dict(nombres=np.array(cols), tipos=np.array(['nominal' if c in E.CAT else 'continuous' for c in cols]))
a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]
np.savez_compressed(E.OUT / 'ebm_ago.npz', X_tr=X(tr.loc[a]), y_tr=y[a].astype(int).values,
                    X_ev=X(tr.loc[ev]), y_ev=tr.TARGET[ev].astype(int).values, idx_ev=np.asarray(ev), **comun)
np.savez_compressed(E.OUT / 'ebm_final.npz', X_tr=X(tr.loc[idx]), y_tr=y[idx].astype(int).values,
                    X_ev=X(te), ids_ev=te.ID_REGISTRO.astype(str).values, **comun)
print('agosto: entrenamiento %d, evaluación %d | final: entrenamiento %d, test %d | %d variables (%d categóricas)' % (
    len(a), len(ev), len(idx), len(te), len(cols), sum(c in E.CAT for c in cols)))
