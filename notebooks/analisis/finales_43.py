"""Finales con envio43 = promedio de envio35, envio39 y envio42 (vie 4 dic, ~5:36 pm; como analisis/finales_70b.py, más LightGBM 65 + TabICL 0.35 = envio42).
Agosto honesto, regla del ingreso en todas, 1000 particiones 30/70 de las filas (como Kaggle), valor esperado del mejor de
cada trío en el 70%, contra envio33 solo. OJO: las 65 variables se eligieron con la mitad h0 de los clientes, así que su
comparación justa es solo en h1: se repite todo con las filas de h1 (la mitad que no se usó para elegir).
Correr desde la raíz, sin CLAVE:  python analisis/finales_70b.py"""
import sys, os, glob, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import experimentos as E
from clave import clave_cliente, marca_ingreso
from features import huella

assert os.environ.get('CLAVE') != 'k2'
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
ev = d.index[d.MI == 3]; y0 = d.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
g = lambda n: pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
T8 = rk(np.mean([np.load(f) for f in F8], 0)); C = rk(g('cat_todas_fsd2_completo'))
a1, a2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * a1 + 1 * a2
A = {'e33': {k: rk(g(f'{k}_fsd2t_completo')) for k in ('xgb', 'prof', 'l127')},
     'red65': {k: rk(g(f'{k}_red65_completo')) for k in ('xgb', 'prof', 'l127')}}
for v, f in (('k2', 'k2'), ('k2sm', 'k2_sinmarca'), ('hsm', 'huella_sinmarca'), ('d1x', 'huella_d1x')):
    Q = np.load(E.OUT / f'clave_ago_{f}.npz'); A[v] = {k: rk(Q[k]) for k in ('xgb', 'prof', 'l127')}
A['mix'] = {k: rk(np.mean([A[v][k] for v in ('e33', 'k2', 'k2sm', 'hsm', 'd1x')], 0)) for k in ('xgb', 'prof', 'l127')}
mz = lambda t: (t['xgb'] + 2 * C + t['prof'] + 4 * t['l127'] + 6 * T8) / 14
V0 = {v: regla(mz(A[v])) for v in ('e33', 'mix', 'red65')}; V0['e42'] = regla(0.65 * A['red65']['prof'] + 0.35 * T8); V0['e43'] = regla(rk(mz(A['mix'])) + rk(mz(A['red65'])) + rk(0.65 * A['red65']['prof'] + 0.35 * T8))


def corre(filas, nombre):
    y = y0[filas]; V = {v: s[filas] for v, s in V0.items()}; N = len(y)
    orden = {v: np.argsort(s, kind='stable') for v, s in V.items()}

    def auc_sub(v, m):
        o = orden[v]; mm = m[o]; yy = y[o][mm]
        p = yy.sum(); n = len(yy) - p
        return (np.arange(1, len(yy) + 1)[yy == 1].sum() - p * (p + 1) / 2) / (p * n)

    rng = np.random.default_rng(2026); B = 1000
    pri = {v: np.empty(B) for v in V}
    for i in range(B):
        m = np.zeros(N, bool); m[rng.choice(N, int(0.3 * N), replace=False)] = True
        for v in V:
            pri[v][i] = auc_sub(v, ~m)
    print('\n%s (%d filas). Cada variante contra e33 en el 70%%: media, P(gana)' % (nombre, N))
    for v in ('mix', 'red65', 'e42', 'e43'):
        dv = pri[v] - pri['e33']; print('  %-6s %+.5f  P %.2f' % (v, dv.mean(), (dv > 0).mean()))
    base = pri['e33'].mean()
    print('  mejor del trío en el 70%, contra e33 solo:')
    for c in (('e33', 'mix', 'red65'), ('mix', 'red65', 'e42'), ('e43', 'mix', 'e42'), ('e43', 'red65', 'e42'), ('e43', 'e33', 'e42'), ('e43', 'mix', 'red65')):
        print('    %-22s %+.5f' % (' + '.join(c), np.maximum.reduce([pri[v] for v in c]).mean() - base))


corre(np.arange(len(y0)), 'agosto completo')
corre(np.where(h == 1)[0], 'solo h1 (honesto para red65)')
