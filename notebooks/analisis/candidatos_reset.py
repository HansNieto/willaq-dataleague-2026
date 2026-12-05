"""Candidatos por si Kaggle devuelve envíos antes del cierre de las 7 pm (vie 4 dic, ~6:08 pm). Agosto honesto (como
promedio_finales.py): (1) promedios de más envíos parecidos (envio33, 34 k2, 35 mix, 36 d1x, 39 red65, 42); (2) la regla con otro
peso para el nivel 2 (cambió el ingreso el mes anterior): rango + 2 x nivel1 + b2 x nivel2, b2 en {0.25, 0.5, 0.75, 1, 1.5};
sobre envio43 (promedio de 35 + 39 + 42). Se mira total, h0 y h1 contra envio33.
Correr desde la raíz, sin CLAVE:  python analisis/candidatos_reset.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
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
auc3 = lambda p: np.array([roc_auc_score(y, p), roc_auc_score(y[h == 0], p[h == 0]), roc_auc_score(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
g = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
T8 = rk(np.mean([np.load(f) for f in F8], 0)); C = rk(g('cat_todas_fsd2_completo'))
b1, b2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s, w2=1.0: rk(s) + 2 * b1 + w2 * b2
print('filas de agosto: nivel 1 %d (TARGET %.3f), nivel 2 %d (TARGET %.3f), resto TARGET %.3f' % (
    b1.sum(), y[b1 == 1].mean(), b2.sum(), y[(b2 == 1) & (b1 == 0)].mean(), y[(b1 == 0) & (b2 == 0)].mean()))
A = {'e33': {k: rk(g(f'{k}_fsd2t_completo')) for k in ('xgb', 'prof', 'l127')},
     'red65': {k: rk(g(f'{k}_red65_completo')) for k in ('xgb', 'prof', 'l127')}}
for v, f in (('k2', 'k2'), ('k2sm', 'k2_sinmarca'), ('hsm', 'huella_sinmarca'), ('d1x', 'huella_d1x')):
    Q = np.load(E.OUT / f'clave_ago_{f}.npz'); A[v] = {k: rk(Q[k]) for k in ('xgb', 'prof', 'l127')}
A['mix'] = {k: rk(np.mean([A[v][k] for v in ('e33', 'k2', 'k2sm', 'hsm', 'd1x')], 0)) for k in ('xgb', 'prof', 'l127')}
mz = lambda t: (t['xgb'] + 2 * C + t['prof'] + 4 * t['l127'] + 6 * T8) / 14
S = {'envio33': mz(A['e33']), 'envio34 (k2)': mz(A['k2']), 'envio35 (mix)': mz(A['mix']), 'envio36 (d1x)': mz(A['d1x']),
     'envio39 (65 var.)': mz(A['red65']), 'envio42 (LGB + TabICL)': 0.65 * A['red65']['prof'] + 0.35 * T8}
R = {k: rk(v) for k, v in S.items()}
S['envio43 = 35 + 39 + 42'] = (R['envio35 (mix)'] + R['envio39 (65 var.)'] + R['envio42 (LGB + TabICL)']) / 3
S['35 + 36 + 39 + 42'] = (R['envio35 (mix)'] + R['envio36 (d1x)'] + R['envio39 (65 var.)'] + R['envio42 (LGB + TabICL)']) / 4
S['33 + 34 + 35 + 36 + 39 + 42'] = sum(R.values()) / 6
S['35 + 39 + 2 x 42'] = (R['envio35 (mix)'] + R['envio39 (65 var.)'] + 2 * R['envio42 (LGB + TabICL)']) / 4
base = auc3(regla(S['envio33']))
for k, s in S.items():
    r = auc3(regla(s)); print('%-30s %.5f (h0 %.5f, h1 %.5f) | contra envio33 %+.5f (h0 %+.5f, h1 %+.5f)' % (k, *r, *(r - base)), flush=True)
print('regla con otro peso para el nivel 2, sobre envio43:')
for w2 in (0.25, 0.5, 0.75, 1.0, 1.5):
    r = auc3(regla(S['envio43 = 35 + 39 + 42'], w2))
    print('  nivel 2 x %.2f: %.5f (h0 %.5f, h1 %.5f) | contra envio33 %+.5f (h0 %+.5f, h1 %+.5f)' % (w2, *r, *(r - base)))
