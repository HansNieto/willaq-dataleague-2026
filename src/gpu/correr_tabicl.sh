#!/bin/bash
# Las 14 corridas de TabICL de envio35 (7 semillas x 2 juegos de variables), con todo el contexto (270 mil filas).
# Es la rama 'final 0' del script que usamos en vast.ai (A100 de 80 GB, imagen pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime).
# En la máquina con GPU, en una carpeta con datos.npz (python src/gpu/exportar.py), tabicl_gpu.py e instalar.sh:
#   bash instalar.sh && bash correr_tabicl.sh
# Salida: out/tabicl_final_completo_sel_ctx0_80_s<semilla>.npy y out/tabicl_final_completo_sel_d1_ctx0_80_s<semilla>.npy
# Ojo: con 270 mil filas de contexto TabICL no es determinista en GPU (misma semilla, dos corridas: hasta 0.0079 de
# diferencia); por eso las 14 predicciones del envío están guardadas en models/tabicl/.
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for s in 7 42 2026 1 3 5 11; do
  SUFIJO=_80 LOTE=2 python tabicl_gpu.py final completo 0 $s
  SUFIJO=_80 COLS=sel_d1 LOTE=2 python tabicl_gpu.py final completo 0 $s
done
