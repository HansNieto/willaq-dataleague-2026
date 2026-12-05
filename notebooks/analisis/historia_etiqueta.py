"""Historia de etiquetas del cliente, probada SIN fuga.
l1honesto.py usó la etiqueta de julio (limpia) como variable de agosto, y esa etiqueta filtra el TARGET de agosto:
YL=1 solo existe si agosto=0, julio original=0 implica agosto=0 y los ambiguos tienen agosto=1. Su "peso óptimo 0" no vale.
Pares limpios (etiquetas originales de mayo y junio, de 1 mes):
  junio   <- mayo (L1)       julio rec <- junio (L1)       julio rec <- mayo (L2)       agosto <- junio (L2)
Para septiembre, L1 = etiqueta de agosto (desembolso en septiembre), que también es limpia.
Se suma w al rango de la mezcla de envio17 cuando la etiqueta previa vale 1 y se mide el AUC.
Correr desde la raíz del proyecto: python analisis/historia_etiqueta.py"""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr
uni = ~tr.duplicated(['HUELLA', 'MI'], keep=False)
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
W17 = dict(xgb=1, cat=2, prof=1, l127=4, tab=3)
K = ['xgb', 'cat', 'prof', 'l127', 'tab']


def etiqueta_previa(ev, k):
    """TARGET del mismo cliente k meses antes, solo de mayo o junio (etiquetas limpias); NaN si no enlaza o la huella se repite."""
    m = uni & (tr.MI <= 1)
    prev = tr.loc[m, ['HUELLA', 'MI']].assign(E=tr.TARGET[m].astype(float).values); prev['MI'] += k
    d = tr.loc[ev, ['HUELLA', 'MI']].reset_index().merge(prev, on=['HUELLA', 'MI'], how='left').set_index('index')
    d.loc[~uni[d.index].values, 'E'] = np.nan
    return d.E.reindex(ev).values


F = {}
for fold in ('jun', 'jul_rec'):
    q = {k: pd.read_parquet(E.OUT / f'oofM_{k}_{fold}.parquet').p for k in K}
    ev = q['xgb'].index
    F[fold] = (ev, (tr.YL if fold == 'jul_rec' else tr.TARGET)[ev].astype(int).values, {k: rk(q[k][ev]) for k in K})
ev = tr.index[tr.MI == 3]; prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
F['ago'] = (ev, tr.TARGET[ev].astype(int).values,
            dict(xgb=rk(prob('oofL_xgb_d1x3_rec')), cat=rk(prob('oofL_cat_d1_rec')), prof=rk(prob('oofL_prof300_s10_d1_rec')),
                 l127=rk(prob('oofL_lgb127_400_s10_d1_rec')), tab=rk(tab)))
PARES = [('jun', 1), ('jul_rec', 1), ('jul_rec', 2), ('ago', 2)]
WS = (-0.05, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)
for fold, k in PARES:
    ev, yv, C = F[fold]; e = etiqueta_previa(ev, k)
    r = rk(sum(v * C[c] for c, v in W17.items()) / sum(W17.values()))
    h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
    base = roc_auc_score(yv, r)
    print('\n%s <- L%d: enlazadas %.0f%%, etiqueta previa=1 en %.1f%%. P(y=1 | previa=1) %.3f, (previa=0) %.3f, (sin enlace) %.3f' % (
        fold, k, 100 * np.mean(~np.isnan(e)), 100 * np.nanmean(e), yv[e == 1].mean(), yv[e == 0].mean(), yv[np.isnan(e)].mean()))
    print('  AUC de la etiqueta previa sola (enlazadas): %.4f;  mezcla envio17: %.5f' % (
        roc_auc_score(yv[~np.isnan(e)], e[~np.isnan(e)]), base))
    print('  dentro de la mezcla, AUC de la etiqueta previa entre rangos parecidos: ' + ' '.join(
        '%.3f' % roc_auc_score(yv[(~np.isnan(e)) & (r >= lo) & (r < lo + .2)], e[(~np.isnan(e)) & (r >= lo) & (r < lo + .2)])
        for lo in (0, .2, .4, .6, .8)))
    for w in WS:
        s = r + w * (e == 1)
        print('  w=%+.2f  %+.5f  (h0 %+.5f  h1 %+.5f)' % (w, roc_auc_score(yv, s) - base,
                                                       roc_auc_score(yv[h == 0], s[h == 0]) - roc_auc_score(yv[h == 0], r[h == 0]),
                                                       roc_auc_score(yv[h == 1], s[h == 1]) - roc_auc_score(yv[h == 1], r[h == 1])))
