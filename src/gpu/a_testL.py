"""Convierte las predicciones de septiembre bajadas de vast.ai (experimentos/gpu/<modelo>_final_<variante>_*.npy, en el orden
de las filas de prueba de exp_limpio.DF) al formato de los demás modelos: experimentos/testL_<variante>_<nombre>.parquet
(ID_REGISTRO, p), para usarlas en recetas.py como '<variante>/<nombre>'.
Uso (desde la raíz del repo): python src/gpu/a_testL.py <archivo.npy> [<archivo.npy> ...] [--promedio nombre]
  sin --promedio: un parquet por archivo (nombre = archivo sin '_final_<variante>')
  con --promedio: un solo parquet con el promedio de los archivos (p. ej., varias semillas)"""
import sys, os, re, glob
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src/
from rutas import EXP
OUT = str(EXP)
ids = pd.read_parquet(os.path.join(OUT, 'vast_orden.parquet')).ID_REGISTRO.values
args = sys.argv[1:]; prom = None
if '--promedio' in args:
    i = args.index('--promedio'); prom = args[i + 1]; args = args[:i] + args[i + 2:]
args = sorted({f for a in args for f in (glob.glob(a) or [a])})   # comodines también en PowerShell; orden fijo de archivos


def partes(f):
    b = os.path.basename(f)[:-4]; m = re.match(r'(.+?)_final_(rec|completo)_(.+)', b)
    return m.group(2), m.group(1) + '_' + m.group(3)


P = [np.load(f) for f in args]
assert all(len(p) == len(ids) for p in P)
if prom:
    var = partes(args[0])[0]
    pd.DataFrame({'ID_REGISTRO': ids, 'p': np.mean(P, 0)}).to_parquet(os.path.join(OUT, f'testL_{var}_{prom}.parquet'), index=False)
    print('escrito', f'testL_{var}_{prom}.parquet', 'con', len(P), 'archivos')
else:
    for f, p in zip(args, P):
        var, n = partes(f)
        pd.DataFrame({'ID_REGISTRO': ids, 'p': p}).to_parquet(os.path.join(OUT, f'testL_{var}_{n}.parquet'), index=False)
        print('escrito', f'testL_{var}_{n}.parquet')
