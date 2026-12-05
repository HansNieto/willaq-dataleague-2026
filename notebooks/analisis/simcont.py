"""Simulación: el modelo final (para sep) aprendió con julio contaminado (julio = desembolsa ago O sep).
Análogo para agosto: contaminar JUNIO con 'desembolsa jul O ago' (ago = etiqueta limpia de julio del mismo cliente)
y ver si predecir AGOSTO empeora."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
tr = L.tr.copy()
uni = ~tr.duplicated(['HUELLA','MI'], keep=False)
jl = tr[uni & (tr.MI==2) & tr.YL.notna()][['HUELLA','YL']].rename(columns={'YL':'YJUL'})
jn = tr[uni & (tr.MI==1)][['HUELLA']].reset_index().merge(jl, on='HUELLA').set_index('index')
y_cont = tr.TARGET.copy()
y_cont[jn.index] = np.maximum(tr.TARGET[jn.index], jn.YJUL)
print('junio: tasa original %.3f -> contaminada %.3f (enlazadas %d)' % (tr.TARGET[tr.MI==1].mean(), y_cont[tr.MI==1].mean(), len(jn)))
idx, y_rec = L.filas_julio('rec')
y_sim = y_rec.copy(); y_sim[jn.index] = y_cont[jn.index]
a = idx[tr.loc[idx,'MI'].values < 3]; ev = tr.index[tr.MI==3]; yv = tr.TARGET[ev].astype(int).values
PX = {**E.p_xgb_optuna(), 'objective':'binary:logistic','tree_method':'hist','max_cat_to_onehot':1,'nthread':16,'verbosity':0,'eval_metric':'auc'}
PL = {'objective':'binary','verbose':-1,'num_threads':16, **E.p_lgb_optuna()}
dv = xgb.DMatrix(tr.loc[ev,E.SEL], yv, enable_categorical=True)
for nm, yy in (('limpio', y_rec), ('junio contaminado', y_sim)):
    for seed in (42, 7):
        m = xgb.train({**PX,'seed':seed}, xgb.DMatrix(tr.loc[a,E.SEL], yy[a].astype(int), enable_categorical=True), 1200, evals=[(dv,'v')], verbose_eval=False)
        r = m.eval_set([(dv,'v')], iteration=0)
        aucs = {n: roc_auc_score(yv, m.predict(dv, iteration_range=(0,n))) for n in (200, 300, 450, 700, 1200)}
        ml = lgb.train({**PL,'seed':seed}, lgb.Dataset(tr.loc[a,E.SEL], yy[a].astype(int)), 700)
        al = {n: roc_auc_score(yv, ml.predict(tr.loc[ev,E.SEL], num_iteration=n)) for n in (200, 300, 450, 700)}
        print('%-18s seed %d | XGB %s | LGB %s' % (nm, seed, ' '.join('%d:%.4f' % kv for kv in aucs.items()), ' '.join('%d:%.4f' % kv for kv in al.items())), flush=True)
