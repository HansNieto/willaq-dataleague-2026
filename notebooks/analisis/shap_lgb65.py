"""SHAP del modelo simple (vie 4 dic, ~4:45 pm; el usuario pide un modelo sencillo con buenas métricas y explicarlo con SHAP).
Modelo: un LightGBM de 63 hojas con las 65 variables (sin las 30 de experimentos/quitar_k65.txt), entrenado como el final
(mayo-agosto, julio 'completo', 350 árboles, 3 semillas), y explicado en las 68,248 filas de septiembre. LightGBM y XGBoost
calculan el SHAP exacto de árboles (TreeSHAP) sin el paquete shap (pred_contrib). Para ver si un ensamble se explica igual,
también se calcula el SHAP del XGBoost (340 rondas) y del LightGBM de 127 hojas (460 árboles) con las mismas 65 variables.
Salidas: experimentos/shap_lgb65_importancia.csv, figuras/shap_importancia.png, figuras/shap_efectos.png, y 2 clientes de
ejemplo en pantalla. Correr desde la raíz, sin CLAVE:  python analisis/shap_lgb65.py"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2

assert os.environ.get('CLAVE') != 'k2'
t0 = time.time()
idx, Y = L.filas_julio('completo')
te = L.DF[L.DF.SET == 'test']
D = pd.concat([L.tr, te])
salida.agrega(D, E.SEL + D1COLS, L.tr.index[L.tr.SALE1.notna()], L.tr.index[L.tr.SALE1.isna()].append(te.index))
D = D.join(agregar_d2(L.DF)[D2COLS].loc[D.index])
EXTRA = [c for c in E.NUMS + E.CAT if c not in E.SEL and c != 'ANTIGUEDAD_PRIMER_DESEM_ENT' and c in D.columns]
quitar = set(open(E.OUT / 'quitar_k65.txt', encoding='utf-8').read().split())
c65 = [c for c in E.SEL + D1COLS + salida.NUEVAS + D2COLS + EXTRA if c not in quitar]
assert len(c65) == 65
Xa, ya, Xs = D.loc[idx, c65], Y[idx].astype(int).values, D.loc[te.index, c65]
print('datos listos: %d filas de entrenamiento, %d de septiembre (%.0fs)' % (len(Xa), len(Xs), time.time() - t0), flush=True)
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)


def shap_lgb(hojas, mcs, n, semillas):
    S = [lgb.train({**LP, 'num_leaves': hojas, 'min_child_samples': mcs, 'seed': s}, lgb.Dataset(Xa, ya), n).predict(Xs, pred_contrib=True)
         for s in semillas]
    return np.mean(S, 0)   # columnas: 65 variables + la base (valor esperado)


S = {'LightGBM 63 hojas': shap_lgb(63, 100, 350, (42, 7, 2026))}
print('SHAP LightGBM 63 listo (%.0fs)' % (time.time() - t0), flush=True)
S['LightGBM 127 hojas'] = shap_lgb(127, 60, 460, (42,))
PX = {**E.p_xgb_optuna(), 'objective': 'binary:logistic', 'tree_method': 'hist', 'max_cat_to_onehot': 1, 'nthread': 16, 'verbosity': 0, 'seed': 42}
try:
    bx = xgb.train(PX, xgb.DMatrix(Xa, ya, enable_categorical=True), 340)
    S['XGBoost'] = bx.predict(xgb.DMatrix(Xs, enable_categorical=True), pred_contribs=True)
except Exception as e:
    print('XGBoost sin SHAP: %s' % e)
print('SHAP de los 3 árboles listo (%.0fs)' % (time.time() - t0), flush=True)

imp = pd.DataFrame({k: np.abs(v[:, :-1]).mean(0) for k, v in S.items()}, index=c65)
imp = imp.sort_values('LightGBM 63 hojas', ascending=False)
imp.to_csv(E.OUT / 'shap_lgb65_importancia.csv')
print('\nimportancia SHAP (promedio de |SHAP| en septiembre, log-odds), 20 primeras:')
print(imp.head(20).round(4).to_string())
print('\n¿coinciden los árboles? spearman de la importancia de las 65 variables:')
print(imp.corr(method='spearman').round(3).to_string())
top = lambda k: set(imp[k].sort_values(ascending=False).index[:10])
ks = list(S)
print('top 10 en común con LightGBM 63: ' + ', '.join('%s %d' % (k, len(top(ks[0]) & top(k))) for k in ks[1:]))

# --- figuras (paleta de referencia del skill dataviz: serie 1 azul, textos #191919 / #666666, fondo blanco)
AZUL, TXT, TXT2, GRILLA = '#257de0', '#191919', '#666666', '#e6e6e6'
os.makedirs('figuras', exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': GRILLA, 'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT,
                     'axes.spines.top': False, 'axes.spines.right': False})
t15 = imp['LightGBM 63 hojas'].head(15)[::-1]
fig, ax = plt.subplots(figsize=(9, 6.2), dpi=160)
ax.barh(range(len(t15)), t15.values, height=0.6, color=AZUL)
ax.set_yticks(range(len(t15))); ax.set_yticklabels(t15.index, fontsize=10)
ax.set_xlabel('Importancia SHAP: efecto promedio en la predicción (|SHAP|, log-odds)')
ax.grid(axis='x', color=GRILLA, lw=0.8); ax.set_axisbelow(True)
for i, v in enumerate(t15.values):
    ax.text(v, i, '  %.3f' % v, va='center', fontsize=9, color=TXT2)
ax.set_title('Las 15 variables que más mueven la predicción\nLightGBM de 65 variables, explicado en septiembre', loc='left', color=TXT, fontsize=13)
fig.tight_layout(); fig.savefig('figuras/shap_importancia.png'); plt.close(fig)


def corto(v):
    a = abs(v)
    return '%.0fk' % (v / 1e3) if a >= 1e4 else ('%.1fk' % (v / 1e3) if a >= 1e3 else ('%.0f' % v if a >= 10 else '%.2f' % v))


s63 = S['LightGBM 63 hojas']
fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), dpi=160)
num6 = [v for v in imp.index if str(Xs[v].dtype) != 'category'][:6]
for ax, v in zip(axs.ravel(), num6):
    j = c65.index(v); x = Xs[v].astype(float).values; s = s63[:, j]
    ok = ~np.isnan(x)
    q = pd.qcut(pd.Series(x[ok]).rank(method='first'), 10, labels=False).values
    mx = np.array([np.median(x[ok][q == b]) for b in range(10)]); ms = np.array([s[ok][q == b].mean() for b in range(10)])
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.plot(range(1, 11), ms, color=AZUL, lw=2, marker='o', ms=6)
    ax.set_xticks(range(1, 11)); ax.set_xticklabels([corto(u) for u in mx], fontsize=8, rotation=45)
    ax.grid(axis='y', color=GRILLA, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(v, loc='left', fontsize=10, color=TXT)
    if (~ok).mean() > 0.01:
        ax.text(0.98, 0.04, 'sin dato: %.0f%% (SHAP %+.2f)' % (100 * (~ok).mean(), s[~ok].mean()), transform=ax.transAxes, ha='right',
                fontsize=8, color=TXT2)
for ax in axs[:, 0]:
    ax.set_ylabel('efecto (SHAP, log-odds)')
for ax in axs[1]:
    ax.set_xlabel('decil de la variable (mediana)')
fig.suptitle('Cómo mueve la predicción cada una de las 6 variables más importantes (arriba de 0 = más probable que desembolse)',
             x=0.01, ha='left', color=TXT, fontsize=12)
fig.tight_layout(); fig.savefig('figuras/shap_efectos.png'); plt.close(fig)
print('\nfiguras: figuras/shap_importancia.png, figuras/shap_efectos.png (%.0fs)' % (time.time() - t0))

base = s63[:, -1].mean(); tot = s63.sum(1); pr = 1 / (1 + np.exp(-tot))
for nom, i in (('el cliente con la predicción más alta', int(np.argmax(tot))), ('un cliente con la predicción mediana', int(np.argsort(tot)[len(tot) // 2]))):
    c = pd.Series(s63[i, :-1], index=c65).sort_values(key=np.abs, ascending=False).head(5)
    print('\n%s (ID %s): probabilidad %.3f (base %.3f)' % (nom, te.ID_REGISTRO.values[i], pr[i], 1 / (1 + np.exp(-base))))
    for v, x in c.items():
        print('   %-36s valor %-12s SHAP %+.3f' % (v, Xs[v].values[i], x))
