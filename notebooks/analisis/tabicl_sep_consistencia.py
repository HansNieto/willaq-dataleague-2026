"""Consistencia de las corridas de TabICL para septiembre (experimentos/gpu/tabicl_final_completo_*.npy) frente a agosto.
En agosto (202 mil filas de contexto) las corridas de distintas semillas se parecen entre sí (spearman 0.97-0.99). En
septiembre con todo el contexto (270 mil filas, la GPU llega al tope de 37.4 GB) SEL + deltas sale inestable: la misma
semilla cambia entre corridas (0.98) y las semillas 7 y 2026 se alejan de las demás (0.80-0.94), sobre todo en las filas sin
historia (deltas faltantes). Aquí se comparan todas las corridas de septiembre: las de 270 mil filas (ctx0) y las de 50000
por mes (ctx50000, 200 mil filas, como agosto).
Correr desde la raíz del proyecto: python analisis/tabicl_sep_consistencia.py"""
import glob, os
import numpy as np, pandas as pd

G = os.path.join('experimentos', 'gpu')
sp = lambda a, b: pd.Series(a).corr(pd.Series(b), method='spearman')
pd.set_option('display.width', 250)
for modo in ('ago', 'final'):
    F = sorted(glob.glob(os.path.join(G, f'tabicl_{modo}_completo_sel*_ctx*_s*.npy')))
    F = [f for f in F if '_c4' not in f and 'ctx0_' in f or 'ctx50000' in f]
    P = {os.path.basename(f)[len(f'tabicl_{modo}_completo_'):-4].replace('_ctx', ' ').replace('_s', ' s'): np.load(f) for f in F}
    k = list(P)
    M = pd.DataFrame([[sp(P[a], P[b]) for b in k] for a in k], index=k, columns=[c.replace(' ', '\n') for c in k])
    print('\n==', modo, '==')
    print(M.round(3).to_string())
