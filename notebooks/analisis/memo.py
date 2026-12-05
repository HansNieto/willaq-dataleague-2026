"""¿La memorización de clientes ayuda o daña? Validación temporal jun/jul.
5 modelos, cada uno sin el 20% de clientes (por huella). Para cada fila del mes validado:
 - 'visto'  = promedio de los 4 modelos que SÍ vieron a ese cliente en meses anteriores
 - 'novisto'= el modelo que NO lo vio
"""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import experimentos as E
tr = E.df[E.df.SET=='train'].copy()
K = 5
fold = (pd.util.hash_pandas_object(tr.HUELLA, index=False).values % K).astype(int)
y = tr.TARGET.values.astype(int); mi = tr.MI.values; X = tr[E.SEL]
R = pd.read_csv(E.OUT/'resultados.csv').set_index('exp')
PX = {**E.p_xgb_optuna(), 'objective':'binary:logistic','tree_method':'hist','max_cat_to_onehot':1,'nthread':16,'verbosity':0}
PL = {'objective':'binary','verbose':-1,'num_threads':16, **E.p_lgb_optuna()}
def fit_pred(mod, a, b, n):
    if mod=='xgb':
        m = xgb.train(PX, xgb.DMatrix(X.iloc[np.where(a)[0] if a.dtype==bool else a], y[a], enable_categorical=True), n)
        return m.predict(xgb.DMatrix(X.iloc[b], enable_categorical=True))
    m = lgb.train(PL, lgb.Dataset(X.iloc[np.where(a)[0] if a.dtype==bool else a], y[a]), n); return m.predict(X.iloc[b])
for mod, exp in (('xgb','xgb_optuna'), ('lgb','lgb_optuna')):
    for m, n in ((1,'jun'), (2,'jul')):
        nr = int(R.loc[exp, f'it_{n}'])
        b = np.where(mi==m)[0]; fb = fold[b]
        preds = np.zeros((K, len(b)))
        for k in range(K):
            a = (mi < m) & (fold != k)
            preds[k] = fit_pred(mod, a, b, nr)
        full = fit_pred(mod, mi < m, b, nr)
        novisto = preds[fb, np.arange(len(b))]
        visto = (preds.sum(0) - novisto) / (K-1)
        ranks = lambda p: pd.Series(p).rank(pct=True).values
        print(mod, n, 'rondas', nr, '| normal(100%%) %.4f | visto(80%%) %.4f | NO visto(80%%) %.4f | mezcla 50/50 %.4f' % (
            roc_auc_score(y[b], full), roc_auc_score(y[b], visto), roc_auc_score(y[b], novisto),
            roc_auc_score(y[b], ranks(visto)+ranks(novisto))), flush=True)
