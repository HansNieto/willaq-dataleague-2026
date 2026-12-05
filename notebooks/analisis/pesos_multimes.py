"""Recetas de mezcla evaluadas en junio, julio (filas reconstruidas) y agosto, y pesos elegidos por el PROMEDIO de los
3 meses en vez de solo agosto (lección del DataFest BCP). Necesita analisis/multimes.py (junio y julio); agosto sale de
los oofL_* de siempre. Correr desde la raíz del proyecto."""
import sys, os, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
K = ['xgb', 'cat', 'prof', 'l127', 'l511', 'tab']
F = {}   # fold -> (y, mitad, {componente: rango})
for fold in ('jun', 'jul_rec'):
    q = {k: pd.read_parquet(E.OUT / f'oofM_{k}_{fold}.parquet').p for k in K}
    ev = q['xgb'].index; yv = (tr.YL if fold == 'jul_rec' else tr.TARGET)[ev].astype(int).values
    F[fold] = (yv, pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2, {k: rk(q[k][ev]) for k in K})
ev = tr.index[tr.MI == 3]; prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
F['ago'] = (tr.TARGET[ev].astype(int).values, pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2,
            dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
                 l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), l511=rk(prob('oofL_memo_l511_m40_250_d1_rec')), tab=rk(tab)))


def aucs(w):
    out = {}
    for f, (yv, h, C) in F.items():
        s = sum(v * C[k] for k, v in w.items() if v) / sum(w.values())
        out[f] = roc_auc_score(yv, s)
    out['prom'] = np.mean([out[f] for f in F])
    return out


print('Componentes solos:')
for k in K:
    a = aucs({k: 1}); print('  %-5s jun %.4f  jul %.4f  ago %.4f  prom %.4f' % (k, a['jun'], a['jul_rec'], a['ago'], a['prom']))
REC = {'envio17 (xgb1 cat2 prof1 l127 4 tab3)': dict(xgb=1, cat=2, prof=1, l127=4, tab=3),
       'envio18 (+ l511 2, l127 2)': dict(xgb=1, cat=2, prof=1, l127=2, l511=2, tab=3),
       'pesos iguales': dict(xgb=1, cat=1, prof=1, l127=1, l511=1, tab=1),
       'sin memorizadores (xgb1 cat2 prof2 tab3)': dict(xgb=1, cat=2, prof=2, tab=3),
       'menos l127 (xgb1 cat2 prof2 l127 2 tab3)': dict(xgb=1, cat=2, prof=2, l127=2, tab=3)}
ref = aucs(REC['envio17 (xgb1 cat2 prof1 l127 4 tab3)'])
print('\nRecetas (diferencia con envio17):')
for n, w in REC.items():
    a = aucs(w)
    print('  %-42s jun %.4f (%+.4f)  jul %.4f (%+.4f)  ago %.4f (%+.4f)  prom %.4f (%+.4f)' % (
        n, a['jun'], a['jun'] - ref['jun'], a['jul_rec'], a['jul_rec'] - ref['jul_rec'], a['ago'], a['ago'] - ref['ago'], a['prom'], a['prom'] - ref['prom']))

res = []
for w in itertools.product((0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3, 4), (0, 1, 2), (1, 2, 3, 4)):
    if sum(w) == 0: continue
    a = aucs(dict(zip(K, w))); res.append((*w, a['jun'], a['jul_rec'], a['ago'], a['prom']))
D = pd.DataFrame(res, columns=K + ['jun', 'jul', 'ago', 'prom'])
for c in ('jun', 'jul', 'ago', 'prom'):
    D['d_' + c] = D[c] - ref[{'jul': 'jul_rec'}.get(c, c)]
D['peor_mes'] = D[['d_jun', 'd_jul', 'd_ago']].min(axis=1)
print('\nRejilla de %d recetas. Mejores por PROMEDIO de los 3 meses:' % len(D))
print(D.sort_values('prom', ascending=False).head(12)[K + ['d_jun', 'd_jul', 'd_ago', 'd_prom', 'peor_mes']].round(5).to_string(index=False))
print('\nMejores mirando SOLO agosto (lo que veníamos haciendo), y cómo les va en junio y julio:')
print(D.sort_values('ago', ascending=False).head(8)[K + ['d_jun', 'd_jul', 'd_ago', 'd_prom', 'peor_mes']].round(5).to_string(index=False))
print('\nMejores por el PEOR mes (que mejoren en los 3):')
print(D.sort_values('peor_mes', ascending=False).head(8)[K + ['d_jun', 'd_jul', 'd_ago', 'd_prom', 'peor_mes']].round(5).to_string(index=False))
D.to_csv(E.OUT / 'pesos_multimes.csv', index=False)
