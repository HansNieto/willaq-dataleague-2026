"""Finales para el 70% privado de Kaggle (vie 4 dic, ~3:25 pm). Correr desde la raíz, sin CLAVE:
  python analisis/finales_70.py
Kaggle evalúa el privado con el 70% del test que no se ve y toma el mejor de los (hasta 3) finales marcados. Aquí, con agosto
honesto como espejo y la regla del ingreso en todas, se mide:
  1. cada variante en agosto completo y por mitades de cliente (h0/h1);
  2. en 1000 particiones al azar 30/70 de las filas (como Kaggle): AUC en el 30% (público) y en el 70% (privado),
     diferencia contra la análoga a envio33, P(ganarle en el 70%), y el valor esperado del mejor de cada trío de finales;
  3. cuánto del +0.00364 que envio33 sacó sobre envio32 en el público se espera que quede en el privado.
Variantes (árboles xgb / LGB prof / LGB 127; CatBoost y TabICL de producción; pesos 1/2/1/4/6 salvo que se diga):
  e33   árboles de producción (huella)                         = envio33
  k2    árboles con la llave k2 (clave.py)                     = envio34
  k2sm  k2 sin las filas marcadas por la regla
  hsm   huella sin las filas marcadas
  d1x   huella + 14 deltas más (D1X=1 en analisis/clave_ago.py)
  mix   promedio de los rankings de las 5 versiones de cada árbol
  mix_t8 / mix_t4  mix con TabICL de peso 8 / 4
  e32   envio32 sin regla (para el punto 3)"""
import sys, os, glob, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
from clave import clave_cliente, marca_ingreso
from features import huella

assert os.environ.get('CLAVE') != 'k2'
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
ev = d.index[d.MI == 3]; y = d.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
g = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
T8 = rk(np.mean([np.load(f) for f in F8], 0)); C = rk(g('cat_todas_fsd2_completo'))
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * a1 + 1 * a2

A = {'e33': {'xgb': rk(g('xgb_fsd2t_completo')), 'prof': rk(g('prof_fsd2t_completo')), 'l127': rk(g('l127_fsd2t_completo'))}}
for v, f in (('k2', 'k2'), ('k2sm', 'k2_sinmarca'), ('hsm', 'huella_sinmarca'), ('d1x', 'huella_d1x')):
    Q = np.load(E.OUT / f'clave_ago_{f}.npz'); A[v] = {k: rk(Q[k]) for k in ('xgb', 'prof', 'l127')}
A['mix'] = {k: rk(np.mean([A[v][k] for v in ('e33', 'k2', 'k2sm', 'hsm', 'd1x')], 0)) for k in ('xgb', 'prof', 'l127')}
mz = lambda t, wt=6: (t['xgb'] + 2 * C + t['prof'] + 4 * t['l127'] + wt * T8) / (8 + wt)
V = {v: regla(mz(A[v])) for v in A}
V['mix_t8'] = regla(mz(A['mix'], 8)); V['mix_t4'] = regla(mz(A['mix'], 4))
E32 = rk(mz(A['e33']))   # envio32/31 sin la regla

auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
b = auc3(V['e33'])
print('agosto completo (h0, h1); diferencia contra e33:')
for v, s in V.items():
    x = auc3(s)
    print('  %-7s %.5f (h0 %.5f, h1 %.5f)  dif %+.5f (h0 %+.5f, h1 %+.5f)  spearman con e33 %.5f' % (
        v, *x, *(x - b), pd.Series(s).corr(pd.Series(V['e33']), method='spearman')))

# AUC rápido en subconjuntos: orden global una vez por variante
orden = {v: np.argsort(s, kind='stable') for v, s in list(V.items()) + [('e32', E32)]}


def auc_sub(v, m):
    o = orden[v]; mm = m[o]; yy = y[o][mm]
    p = yy.sum(); n = len(yy) - p
    return (np.arange(1, len(yy) + 1)[yy == 1].sum() - p * (p + 1) / 2) / (p * n)


rng = np.random.default_rng(2026); B = 1000; N = len(y)
pub = {v: np.empty(B) for v in orden}; pri = {v: np.empty(B) for v in orden}
for i in range(B):
    m = np.zeros(N, bool); m[rng.choice(N, int(0.3 * N), replace=False)] = True
    for v in orden:
        pub[v][i] = auc_sub(v, m); pri[v][i] = auc_sub(v, ~m)

print('\n1000 particiones 30/70. e33: 30%% media %.5f sd %.5f | 70%% media %.5f sd %.5f | corr(30%%, 70%%) %.2f' % (
    pub['e33'].mean(), pub['e33'].std(), pri['e33'].mean(), pri['e33'].std(), np.corrcoef(pub['e33'], pri['e33'])[0, 1]))
print('variante - e33 en el 70%: media, sd, P(gana a e33)')
for v in V:
    if v == 'e33': continue
    dv = pri[v] - pri['e33']
    print('  %-7s %+.5f  sd %.5f  P %.2f' % (v, dv.mean(), dv.std(), (dv > 0).mean()))

print('\nmejor de cada trío de finales en el 70% (Kaggle toma el mejor), contra e33 solo:')
base = pri['e33'].mean(); res = []
cand = [v for v in V if v != 'e33']
for c in itertools.combinations(cand, 2):
    mx = np.maximum.reduce([pri['e33']] + [pri[v] for v in c])
    res.append(('e33 + ' + ' + '.join(c), mx.mean() - base))
for c in itertools.combinations(cand, 3):
    mx = np.maximum.reduce([pri[v] for v in c])
    res.append((' + '.join(c), mx.mean() - base))
res.append(('e33 + e32 (finales de hoy)', np.maximum(pri['e33'], pri['e32']).mean() - base))
for nom, gan in sorted(res, key=lambda r: -r[1])[:10] + [res[-1]]:
    print('  %-34s %+.5f' % (nom, gan))

g30 = pub['e33'] - pub['e32']; g70 = pri['e33'] - pri['e32']
bb = np.polyfit(g30, g70, 1)
print('\nregla (e33 - e32): 30%% %+.5f ± %.5f | 70%% %+.5f ± %.5f | corr %.2f' % (g30.mean(), g30.std(), g70.mean(), g70.std(), np.corrcoef(g30, g70)[0, 1]))
print('si en el 30%% la regla sumó +0.00364 (lo de Kaggle), en el 70%% se espera %+.5f' % np.polyval(bb, 0.00364))
