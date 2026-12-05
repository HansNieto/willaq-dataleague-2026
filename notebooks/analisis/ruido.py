"""1) Simulación de contaminación (agosto): diferencia AUC, correlación, desplazamiento de ranking del grupo jul=1,
   y ruido de la diferencia en submuestras de 30% (como el público).
2) Lo mismo para los deltas (base vs D1) en agosto."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS
tr = L.tr.copy()
uni = ~tr.duplicated(['HUELLA','MI'], keep=False)
jl = tr[uni & (tr.MI==2) & tr.YL.notna()][['HUELLA','YL']].rename(columns={'YL':'YJUL'})
jn = tr[uni & (tr.MI==1)][['HUELLA']].reset_index().merge(jl, on='HUELLA').set_index('index')
idx, y_rec = L.filas_julio('rec')
y_sim = y_rec.copy(); y_sim[jn.index] = np.maximum(tr.TARGET[jn.index], jn.YJUL)
a = idx[tr.loc[idx,'MI'].values < 3]; ev = tr.index[tr.MI==3]; yv = tr.TARGET[ev].astype(int).values
PX = {**E.p_xgb_optuna(), 'objective':'binary:logistic','tree_method':'hist','max_cat_to_onehot':1,'nthread':16,'verbosity':0}
def fit(cols, yy, n=380, seeds=(42,7)):
    return np.mean([xgb.train({**PX,'seed':s}, xgb.DMatrix(tr.loc[a,cols], yy[a].astype(int), enable_categorical=True), n)
                    .predict(xgb.DMatrix(tr.loc[ev,cols], enable_categorical=True)) for s in seeds], 0)
p_clean = fit(E.SEL, y_rec); p_cont = fit(E.SEL, y_sim); p_d1 = fit(E.SEL + D1COLS, y_rec)
# grupo jul=1 (cliente desembolsó en agosto) en agosto
prev = tr.loc[uni & (tr.MI==2) & tr.YL.notna(), ['HUELLA']].assign(J=tr.YL)
g = tr.loc[ev, ['HUELLA']].reset_index().merge(prev, on='HUELLA', how='left').set_index('index').J.reindex(ev).values
rk = lambda p: pd.Series(p).rank(pct=True).values
rs = np.random.RandomState(0)
def resumen(nombre, p1, p0):
    d = roc_auc_score(yv, p1) - roc_auc_score(yv, p0)
    diffs = []
    for _ in range(300):
        m = rs.rand(len(yv)) < .3
        diffs.append(roc_auc_score(yv[m], p1[m]) - roc_auc_score(yv[m], p0[m]))
    diffs = np.array(diffs)
    print('%-22s dif total %+.4f | en 30%%: media %+.4f  DE %.4f  P(dif<=+0.0001) %.2f | Spearman %.4f | rank grupo jul=1: %.4f -> %.4f' % (
        nombre, d, diffs.mean(), diffs.std(), (diffs <= 0.0001).mean(), pd.Series(p1).corr(pd.Series(p0), method='spearman'),
        rk(p0)[g==1].mean(), rk(p1)[g==1].mean()))
resumen('limpio vs contaminado', p_clean, p_cont)
resumen('deltas vs base', p_d1, p_clean)
