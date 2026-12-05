"""TabICL con contexto armado por cliente. Para cada trozo de agosto, el contexto lleva la historia (mayo-julio) de esos
mismos clientes (misma huella) + una muestra al azar. Así TabICL puede "memorizar" como los LGB grandes.
Agosto honesto (julio limpio). Uso (desde la raíz): python analisis/tabicl_cliente.py <semilla> [n_azar=5000] [trozos=17]"""
import sys, os, time; sys.path.insert(0, os.getcwd())
os.environ['HF_HUB_OFFLINE'] = '1'
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, psutil
torch.set_num_threads(16)
from tabicl import TabICLClassifier
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E

tr = L.tr; idx, y = L.filas_julio('rec')


def X(dd):
    z = dd[E.SEL].copy()
    for c in z.columns:
        if c in E.CAT: z[c] = z[c].cat.codes
    return z.astype('float32')


a = idx[tr.loc[idx, 'MI'].values < 3]; ev = tr.index[tr.MI == 3]
Xa = X(tr.loc[a]); ya = y[a].astype(int).values; Xe = X(tr.loc[ev]); yv = tr.TARGET[ev].astype(int).values
hu_a = tr.loc[a, 'HUELLA'].values; hu_e = tr.loc[ev, 'HUELLA'].values
grupos = pd.Series(np.arange(len(a))).groupby(hu_a).indices          # huella -> posiciones en entrenamiento
s = int(sys.argv[1]); n_azar = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
n_tr = int(sys.argv[3]) if len(sys.argv) > 3 else 17
rng = np.random.default_rng(s); vacio = np.array([], dtype=int)
p = np.zeros(len(ev)); t0 = time.time()
for i, c in enumerate(np.array_split(rng.permutation(len(ev)), n_tr)):
    propias = np.concatenate([grupos.get(h, vacio) for h in np.unique(hu_e[c])])
    ctx = np.unique(np.concatenate([propias, rng.choice(len(a), n_azar, replace=False)]))
    m = TabICLClassifier(n_estimators=4, kv_cache=True, device='cpu', random_state=s, batch_size=1).fit(Xa.iloc[ctx], ya[ctx])
    p[c] = m.predict_proba(Xe.iloc[c])[:, 1]; del m
    libre = psutil.virtual_memory().available / 2 ** 30
    print('trozo %d/%d: contexto %d (propias %d)  %ds  RAM libre %.1f GB' % (i + 1, n_tr, len(ctx), len(propias), time.time() - t0, libre), flush=True)
    if libre < 4: sys.exit('RAM libre < 4 GB: se corta')
print('TabICL por cliente, semilla %d: AUC %.4f  %ds' % (s, roc_auc_score(yv, p), time.time() - t0), flush=True)
pd.Series(p, index=ev).rename('p').to_frame().to_parquet(E.OUT / f'oofL_tabicl_cli_s{s}_rec.parquet')
