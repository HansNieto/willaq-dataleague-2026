"""Etiqueta de 2 meses en un modelo con todos los meses de entrenamiento (agosto honesto).
mayo/junio enlazados con el mes siguiente: etiqueta 2 meses (y2) o suave (y1+y2)/2; julio (rec): y1.
Correr desde la raíz del proyecto."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr; idx, y = L.filas_julio('rec'); cols = E.SEL + D1COLS
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
a = idx[tr.loc[idx, 'MI'].values < 3]

lab = tr.loc[a, ['HUELLA', 'MI']].assign(y1=y[a].astype(int).values)
un = ~lab.duplicated(['HUELLA', 'MI'], keep=False)
sig = lab.loc[un, ['HUELLA', 'MI', 'y1']].rename(columns={'y1': 'y_sig'}).assign(MI=lambda d: d.MI - 1)
lab = lab.reset_index().merge(sig, on=['HUELLA', 'MI'], how='left').set_index('index').loc[a]
lab.loc[~un.values, 'y_sig'] = np.nan
enl = (lab.MI < 2) & lab.y_sig.notna()                       # mayo/junio con mes siguiente conocido
y2 = np.where(enl, np.maximum(lab.y1, lab.y_sig.fillna(0)), lab.y1).astype(float)
ysuave = np.where(enl, (lab.y1 + np.maximum(lab.y1, lab.y_sig.fillna(0))) / 2, lab.y1).astype(float)
print('filas %d, enlazadas mayo/junio %d; tasa y1 %.3f, y2 %.3f' % (len(a), enl.sum(), lab.y1.mean(), y2.mean()), flush=True)

P = dict(learning_rate=.05, num_leaves=63, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8,
         bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
Xa, Xe = tr.loc[a, cols], tr.loc[ev, cols]
VAR = {'y1 (actual)': ('binary', lab.y1.values.astype(float), None),
       'y2 mayo/jun + y1 jul': ('cross_entropy', y2, None),
       'suave mayo/jun + y1 jul': ('cross_entropy', ysuave, None),
       'y2 solo enlazadas + jul': ('cross_entropy', y2, (enl | (lab.MI == 2)).values)}
O = {}
for n_, (obj, et, sel) in VAR.items():
    Xt, yt = (Xa, et) if sel is None else (Xa[sel], et[sel])
    ms = [lgb.train({**P, 'objective': obj, 'seed': s}, lgb.Dataset(Xt, yt), 400) for s in (42, 7, 2026)]
    for n in (200, 300, 400):
        p = np.mean([m.predict(Xe, num_iteration=n) for m in ms], 0); O[(n_, n)] = p
    print('%-26s' % n_, '  '.join('%d: %.4f' % (n, roc_auc_score(yv, O[(n_, n)])) for n in (200, 300, 400)), flush=True)
for n_ in VAR:
    nom = {'y1 (actual)': 'y1', 'y2 mayo/jun + y1 jul': 'y2', 'suave mayo/jun + y1 jul': 'suave', 'y2 solo enlazadas + jul': 'y2enl'}[n_]
    pd.Series(O[(n_, 300)], index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_etq_{nom}_300_d1_rec.parquet')

prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
auc3 = lambda s: (roc_auc_score(yv, s), roc_auc_score(yv[half == 0], s[half == 0]), roc_auc_score(yv[half == 1], s[half == 1]))
t10 = prob('oofL_tabicl_ctx10000_s42_rec')
resto = (rk(prob('oofL_xgb_d1x3_rec')) + 2 * rk(prob('oofL_cat_d1_rec')) + 4 * rk(prob('oofL_lgb127_400_s10_d1_rec'))
         + 3 * rk((2 * t10 + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4))
ref = auc3((resto + rk(prob('oofL_prof300_s10_d1_rec'))) / 11); print('\nenvio17 %.4f (h0 %.4f h1 %.4f)' % ref)
for n_ in VAR:
    r = rk(O[(n_, 300)])
    out = ['en vez de prof %+.4f (%+.4f/%+.4f)' % tuple(np.subtract(auc3((resto + r) / 11), ref))]
    out += ['sumado peso %d %+.4f (%+.4f/%+.4f)' % ((w,) + tuple(np.subtract(auc3((resto + rk(prob('oofL_prof300_s10_d1_rec')) + w * r) / (11 + w)), ref))) for w in (2, 4)]
    print('%-26s' % n_, ' | '.join(out))
