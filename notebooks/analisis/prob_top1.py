"""¿Qué tan probable es quedar 1.º en el privado? (vie 4 dic, ~5:25 pm; pregunta del usuario). El privado es el 70% del test y el
público el 30%. Lo que importa es el ruido de la DIFERENCIA de AUC entre nuestro envío y el de otro equipo en un 30% al azar:
depende de cuánto se parecen los dos modelos. Se mide en agosto (68 mil filas, como septiembre) entre envio33 y modelos de
parecido distinto (el LightGBM solo, TabICL solo, EBM solo, envio33 sin la regla). Con ese ruido, dada la ventaja en el público,
la del privado ~ Normal(ventaja pública, sd * raíz(1 + 3/7)); el ruido propio es común a todas las comparaciones (simulación).
Correr desde la raíz, sin CLAVE:  python analisis/prob_top1.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from clave import clave_cliente, marca_ingreso

assert os.environ.get('CLAVE') != 'k2'
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
tr = L.tr
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
b1, b2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * b1 + 1 * b2
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
TAB, CAT = rk(np.mean([np.load(f) for f in F8], 0)), g('cat_todas_fsd2_completo')
mz = (g('xgb_fsd2t_completo') + 2 * CAT + g('prof_fsd2t_completo') + 4 * g('l127_fsd2t_completo') + 6 * TAB) / 14
E33 = regla(mz)
X = {'LightGBM solo + regla': regla(g('prof_red65_completo')), 'TabICL solo + regla': regla(TAB),
     'EBM + regla': regla(rk(np.load(E.OUT / 'ebm2_ago_k65_i50_pred.npy'))), 'envio33 sin la regla': mz}
rng = np.random.default_rng(0)
S = [rng.random(len(y)) < 0.3 for _ in range(400)]
print('AUC agosto envio33 %.5f' % roc_auc_score(y, E33))
sds = {}
for k, p in X.items():
    D = np.array([roc_auc_score(y[s], E33[s]) - roc_auc_score(y[s], p[s]) for s in S])
    sds[k] = D.std()
    print('%-24s spearman con envio33 %.3f | diferencia en agosto %+.5f | sd de la diferencia en un 30%% al azar %.5f' % (
        k, pd.Series(p).corr(pd.Series(E33), method='spearman'), roc_auc_score(y, E33) - roc_auc_score(y, p), D.std()), flush=True)
# leaderboard público a las 5:23 pm (nosotros 0.729179)
LB = {'Wiskiti': 0.728819, 'Deepthink': 0.728614, 'DataTech': 0.727840, 'LOS MONOS TIMBEROS': 0.727525, 'Datateros': 0.726803,
      'BLAD 26': 0.726495, 'Los hipergaláticos': 0.725772, 'Liunks': 0.725114, 'CHICHOS UNALM': 0.723665, '404 Sleep Not Found': 0.723460,
      'Ctrl Sur': 0.723400}
gap = 0.729179 - np.array(list(LB.values()))
print('\nventaja en el público: ' + ', '.join('%s %+.5f' % (k, v) for k, v in zip(LB, gap)))
for sd in sorted(set(np.round(list(sds.values()), 5))):
    su = sd * np.sqrt(1 + 3 / 7) / np.sqrt(2)          # ruido de cada equipo en el privado, dado su público
    u0 = rng.normal(0, su, 200000); uk = rng.normal(0, su, (200000, len(gap)))
    lead = gap[None, :] + u0[:, None] - uk          # ventaja en el privado contra cada equipo
    pos = 1 + (lead < 0).sum(1)
    print('sd %.5f: P(1.º) %.2f | P(top 3) %.2f | P(top 5) %.2f | P(top 10) %.3f | P(ganarle a Wiskiti) %.2f, a Deepthink %.2f' % (
        sd, (pos == 1).mean(), (pos <= 3).mean(), (pos <= 5).mean(), (pos <= 10).mean(), (lead[:, 0] > 0).mean(), (lead[:, 1] > 0).mean()))
