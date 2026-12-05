"""EBM interpretable con las K variables más útiles (vie 4 dic, ~4:35 pm; el usuario pide un modelo de resultados parecidos,
más interpretable, con menos variables y un solo modelo). EBM = modelo aditivo de InterpretML: una curva por variable + unos
pocos pares de interacción; cada predicción se explica sumando esas curvas. Configuración de analisis/ebm.py (DataFest).
Variables: las K primeras de experimentos/podar_importancia.csv (importancia por permutación en la mitad h0 de agosto).
Corre con el entorno del DataFest (sin pyarrow; datos de analisis/ebm_datos2.py):
  python -I analisis/ebm2.py <ago|final> <K> [interacciones=20] [bolsas=8] [sin_psale=0]
Guarda experimentos/ebm2_<corte>_k<K>_i<inter>[_sp]_pred.npy; en agosto, AUC sin y con la regla del ingreso (total, h0, h1)."""
import sys, time, csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score

corte, K = sys.argv[1], int(sys.argv[2])
inter = int(sys.argv[3]) if len(sys.argv) > 3 else 20
bolsas = int(sys.argv[4]) if len(sys.argv) > 4 else 8
sin_psale = len(sys.argv) > 5 and sys.argv[5] == '1'
D = Path(__file__).resolve().parent.parent / 'experimentos'
z = np.load(D / f'ebm2_{corte}.npz', allow_pickle=False)
nombres = [str(s) for s in z['nombres']]
with open(D / 'podar_importancia.csv', encoding='utf-8') as f:
    orden = [r[0] for r in csv.reader(f)][1:]   # ya viene ordenado por h0, de más a menos útil
if sin_psale:
    orden = [v for v in orden if v != 'psale']
vars_ = orden[:K]; j = [nombres.index(v) for v in vars_]
m = ExplainableBoostingClassifier(feature_names=vars_, feature_types=[str(z['tipos'][i]) for i in j], interactions=inter,
                                  outer_bags=bolsas, inner_bags=0, learning_rate=0.03, max_leaves=2, min_samples_leaf=4,
                                  max_bins=256, max_interaction_bins=32, smoothing_rounds=75, greedy_ratio=10,
                                  early_stopping_rounds=100, validation_size=0.15, n_jobs=16, random_state=42)
t0 = time.time(); m.fit(z['X_tr'][:, j], z['y_tr'])
p = m.predict_proba(z['X_ev'][:, j])[:, 1]
suf = '_sp' if sin_psale else ''
np.save(D / f'ebm2_{corte}_k{K}_i{inter}{suf}_pred.npy', p)
print('EBM %s: %d variables%s, %d interacciones, %d bolsas, %.0f s' % (corte, K, ' (sin psale)' if sin_psale else '', inter, bolsas,
                                                                        time.time() - t0), flush=True)
if 'y_ev' in z.files:
    y, h = z['y_ev'], z['h']
    auc3 = lambda s: (roc_auc_score(y, s), roc_auc_score(y[h == 0], s[h == 0]), roc_auc_score(y[h == 1], s[h == 1]))
    r = rankdata(p) / len(p) + 2 * z['n1'] + 1 * z['n2']
    print('  sin regla %.5f (h0 %.5f, h1 %.5f) | con regla %.5f (h0 %.5f, h1 %.5f)' % (*auc3(p), *auc3(r)))
print('  términos más importantes:')
for n, v in sorted(zip(m.term_names_, m.term_importances()), key=lambda t: -t[1])[:15]:
    print('    %-60s %.4f' % (n, v))
try:   # curvas de cada variable (para graficar en la presentación); nunca rompe la corrida
    import json
    ex = m.explain_global(); cur = {}
    for i, n in enumerate(m.term_names_):
        dd = ex.data(i)
        cur[n] = {k: (np.asarray(v).tolist() if hasattr(v, '__len__') and not isinstance(v, str) else v)
                  for k, v in dd.items() if k in ('names', 'scores', 'lower_bounds', 'upper_bounds', 'density')}
    cur['_importancia'] = dict(zip(m.term_names_, [float(v) for v in m.term_importances()]))
    json.dump(cur, open(D / f'ebm2_{corte}_k{K}_i{inter}{suf}_curvas.json', 'w', encoding='utf-8'), default=str)
except Exception as e:
    print('  (no se guardaron las curvas: %s)' % e)
