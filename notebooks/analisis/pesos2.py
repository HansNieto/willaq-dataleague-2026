"""Mezcla por ranking en agosto honesto (julio limpio): receta de envio14 + modelos diversos de diversos.py.
Correr desde la raíz del proyecto. Estabilidad: dos mitades de clientes (h0, h1)."""
import sys, os, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)


def prob(f):
    return pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]


def rk(p):
    return pd.Series(np.asarray(p)).rank(pct=True).values


def auc3(s):
    return (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))


B = {'xgb_d1': rk(prob('oofL_xgb_d1x3_rec')), 'lgb_d1': rk(prob('oofL_lgb_d1x3_rec')),
     'cat_d1': rk(prob('oofL_cat_d1_rec')), 'tabicl': rk(prob('oofL_tabicl_rec')),
     'prof300': rk((prob('oofL_lgbprof200_d1_rec') + prob('oofL_lgbprof400_d1_rec')) / 2)}
W14 = {'xgb_d1': 2, 'lgb_d1': 1, 'cat_d1': 2, 'tabicl': 1, 'prof300': 4}
s14 = sum(W14[k] * B[k] for k in W14) / 10
a0 = auc3(s14)
print('envio14 (2/1/2/1/4)  %.4f  h0 %.4f  h1 %.4f\n' % a0)

NUEVOS = ['rf', 'et', 'lgbdart', 'xgbprof200', 'xgbprof300', 'xgbprof500', 'lgb127_150', 'lgb127_250', 'lgb127_400']
N = {n: rk(prob(f'oofL_{n}_d1_rec')) for n in NUEVOS if (E.OUT / f'oofL_{n}_d1_rec.parquet').exists()}
print('%-12s %7s %6s | %s' % ('modelo', 'solo', 'corr', '  '.join('a=%.2f (h0/h1)' % a for a in (.1, .2, .3, .4))))
mejor = {}
for n, r in N.items():
    corr = np.corrcoef(r, rk(s14))[0, 1]
    fila = []
    for a in (.1, .2, .3, .4):
        t = auc3((1 - a) * s14 + a * r)
        fila.append('%.4f (%+.4f/%+.4f)' % (t[0], t[1] - a0[1], t[2] - a0[2]))
        mejor[n] = max(mejor.get(n, 0), t[0])
    print('%-12s %.4f %6.3f | %s' % (n, roc_auc_score(yv, r), corr, '  '.join(fila)))

# rejilla completa: base + los 2 nuevos que más suman
top = sorted(mejor, key=mejor.get, reverse=True)[:2]
print('\nrejilla con', top)
M = {**B, **{n: N[n] for n in top}}; K = list(M); res = []
for w in itertools.product(range(0, 11), repeat=len(K)):
    if sum(w) != 10: continue
    res.append((*w, roc_auc_score(yv, sum(wi * M[k] for wi, k in zip(w, K)))))
D = pd.DataFrame(res, columns=K + ['auc']).sort_values('auc', ascending=False)
H = []
for _, f in D.head(12).iterrows():
    s = sum(f[k] * M[k] for k in K); t = auc3(s); H.append((t[1], t[2]))
D12 = D.head(12).copy(); D12['h0'] = [h[0] for h in H]; D12['h1'] = [h[1] for h in H]
print(D12.round(4).to_string(index=False))
for k in top:
    print('mejor sin %-12s %.4f' % (k, D[D[k] == 0].auc.max()))
