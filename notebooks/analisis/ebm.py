"""EBM (InterpretML 0.7.8), la mejor familia del DataFest BCP: modelo aditivo (una curva por variable + pares de
interacción detectados con FAST), muy distinto de los LGB profundos. Corre con el entorno del DataFest:
  python -I analisis/ebm.py <ago|final> [bolsas=16] [lr=0.03] [interacciones=10]
Lee experimentos/ebm_<corte>.npz (analisis/ebm_datos.py) y guarda experimentos/ebm_<corte>_b<bolsas>_i<inter>_pred.npy."""
import sys, time
from pathlib import Path
import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score

corte = sys.argv[1]
bolsas = int(sys.argv[2]) if len(sys.argv) > 2 else 16
lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
inter = int(sys.argv[4]) if len(sys.argv) > 4 else 10
D = Path(__file__).resolve().parent.parent / 'experimentos'
z = np.load(D / f'ebm_{corte}.npz', allow_pickle=False)
# configuración del DataFest (cortes de 1 split, suavizado, boosting cíclico + greedy), con lr más alto por tiempo
m = ExplainableBoostingClassifier(feature_names=[str(s) for s in z['nombres']], feature_types=[str(s) for s in z['tipos']],
                                  interactions=inter, outer_bags=bolsas, inner_bags=0, learning_rate=lr, max_leaves=2,
                                  min_samples_leaf=4, max_bins=256, max_interaction_bins=32, smoothing_rounds=75,
                                  greedy_ratio=10, early_stopping_rounds=100, validation_size=0.15, n_jobs=16, random_state=42)
t0 = time.time(); m.fit(z['X_tr'], z['y_tr'])
p = m.predict_proba(z['X_ev'])[:, 1]
np.save(D / f'ebm_{corte}_b{bolsas}_i{inter}_pred.npy', p)
print('EBM %s: %d bolsas, lr %s, %d interacciones, %.0f s' % (corte, bolsas, lr, inter, time.time() - t0), flush=True)
if 'y_ev' in z.files:
    print('AUC %.4f' % roc_auc_score(z['y_ev'], p))
print('términos más importantes:')
for n, v in sorted(zip(m.term_names_, m.term_importances()), key=lambda t: -t[1])[:25]:
    print('  %-55s %.4f' % (n, v))
