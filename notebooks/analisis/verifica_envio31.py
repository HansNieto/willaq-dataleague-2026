"""Chequeos de envio31 (árboles de envio32 + TabICL de 270 mil filas en la A100 de 80 GB) antes de subirlo:
spearman entre el TabICL de 270 mil filas y el de 200 mil (septiembre), entre semillas, y entre envio31 y envio32; filas, IDs y
nulos contra la plantilla. Correr desde la raíz del proyecto: python analisis/verifica_envio31.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd

sp = lambda x, y: pd.Series(np.asarray(x)).corr(pd.Series(np.asarray(y)), method='spearman')
t270 = pd.read_parquet('experimentos/testL_completo_tabicl_270k.parquet')
t200 = pd.read_parquet('experimentos/testL_completo_tabicl_200k.parquet')
assert (t270.ID_REGISTRO.values == t200.ID_REGISTRO.values).all()
print('TabICL septiembre: spearman 270k vs 200k %.5f' % sp(t270.p, t200.p))
F = sorted(f for f in glob.glob('experimentos/gpu/tabicl_final_completo_sel*_ctx0_80_s*.npy'))
print('%d corridas de 270k: %s' % (len(F), [os.path.basename(f) for f in F]))
R = {os.path.basename(f): np.load(f) for f in F}
k = list(R)
pares = [sp(R[a], R[b]) for i, a in enumerate(k) for b in k[i + 1:]]
print('spearman entre corridas de 270k: mín %.4f, mediana %.4f' % (min(pares), np.median(pares)))
e31, e32 = pd.read_csv('envios/envio31_tabicl_270k.csv'), pd.read_csv('envios/envio32_22variables.csv')
pl = pd.read_csv('datos/plantilla_envio.csv')
assert list(e31.columns) == list(pl.columns) and len(e31) == len(pl) and set(e31.ID_REGISTRO) == set(pl.ID_REGISTRO)
assert (e31.ID_REGISTRO.values == e32.ID_REGISTRO.values).all()
print('envio31: filas %d, nulos %d, rango [%.4f, %.4f] | spearman con envio32 %.5f' % (
    len(e31), e31.isna().sum().sum(), e31.iloc[:, 1].min(), e31.iloc[:, 1].max(), sp(e31.iloc[:, 1], e32.iloc[:, 1])))
