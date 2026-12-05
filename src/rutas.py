"""Rutas del repositorio; los scripts de src/ las toman de aquí.
  data/          archivos del reto (no se suben, ver data/README.md). Si están en otra carpeta: variable DATOS_DIR
  models/        parámetros congelados y predicciones guardadas (ver models/README.md)
  experimentos/  salidas intermedias de los scripts (se crea sola; no se sube)
  envios/        envíos generados (se crea sola; no se sube)"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATA = Path(os.environ['DATOS_DIR']) if os.environ.get('DATOS_DIR') else RAIZ / 'data'
MODELS = RAIZ / 'models'
EXP = RAIZ / 'experimentos'
ENVIOS = RAIZ / 'envios'
