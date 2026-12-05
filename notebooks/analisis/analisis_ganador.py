"""Análisis del modelo ganador envio35_mix_regla (vie 4 dic, noche; para MODELOS_FINALES.md §15).
Agosto honesto (mayo-julio 'completo' -> agosto), con las predicciones ya guardadas de cada componente (como
scratchpad componentes_md.py / analisis/candidatos_reset.py) y, para SHAP, un LightGBM de 63 hojas y 95 variables
(5 semillas, 300 árboles; misma preparación que analisis/podar_ago.py).
  A. AUC del ensamble reconstruido; deciles, lift y captura; AUC por segmento.
  B. Aporte de cada componente: quitarlo de la mezcla (pesos renormalizados), h0/h1.
  C. SHAP (pred_contrib) del LightGBM: importancia, dirección y dependencia por quintiles; junto a la permutación
     guardada en experimentos/podar_importancia.csv.
  D. Deriva agosto -> septiembre (PSI) de las variables más importantes y del puntaje en septiembre por segmento.
Correr desde la raíz, sin CLAVE:  python analisis/analisis_ganador.py   (guarda experimentos/ganador_*.csv)"""
import sys, os, glob, time; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida
from historia import D1COLS, D2COLS, agregar_d2
from clave import clave_cliente, marca_ingreso
from features import cargar, huella

assert os.environ.get('CLAVE') != 'k2'
t0 = time.time()
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
tr = L.tr.copy()
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(huella(d).loc[ev], index=False).values % 2
auc = lambda yy, p: roc_auc_score(yy, p) if 0 < yy.sum() < len(yy) else np.nan
auc3 = lambda p: np.array([auc(y, p), auc(y[h == 0], p[h == 0]), auc(y[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
b1, b2 = n1.loc[ev].values, n2.loc[ev].values
regla = lambda s: rk(s) + 2 * b1 + b2

# ---------------- A. ensamble de agosto
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
assert len(F8) == 8
C = {'TabICL': rk(np.mean([np.load(f) for f in F8], 0)), 'CatBoost': g('cat_todas_fsd2_completo')}
base = {'XGBoost': g('xgb_fsd2t_completo'), 'LightGBM 63h': g('prof_fsd2t_completo'), 'LightGBM 127h': g('l127_fsd2t_completo')}
for k, cod in (('XGBoost', 'xgb'), ('LightGBM 63h', 'prof'), ('LightGBM 127h', 'l127')):
    vs = [base[k]] + [rk(np.load(E.OUT / f'clave_ago_{f}.npz')[cod]) for f in ('k2', 'k2_sinmarca', 'huella_sinmarca', 'huella_d1x')]
    C[k] = rk(np.mean(vs, 0))
W = {'XGBoost': 1, 'CatBoost': 2, 'LightGBM 63h': 1, 'LightGBM 127h': 4, 'TabICL': 6}
mezcla = lambda w: sum(w[k] * C[k] for k in w) / sum(w.values())
S = mezcla(W); F = regla(S)
print('A. envio35 en agosto: sin regla %.5f | con regla %.5f (h0 %.5f, h1 %.5f)  [esperado 0.73127]' % (auc(y, S), *auc3(F)))

dec = pd.qcut(pd.Series(F).rank(method='first', ascending=False), 10, labels=range(1, 11)).values
T = pd.DataFrame({'dec': dec, 'y': y}).groupby('dec').y.agg(['size', 'sum', 'mean'])
T['lift'] = T['mean'] / y.mean(); T['captura_acum'] = T['sum'].cumsum() / y.sum()
print('\nDeciles de agosto (1 = puntaje más alto). Tasa base %.4f, positivos %d' % (y.mean(), y.sum()))
print(T.round(4).to_string())
T.to_csv(E.OUT / 'ganador_deciles.csv')
orden = np.argsort(-F)
for q in (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
    k = int(round(q * len(y))); s = y[orden[:k]]
    print('  top %4.0f%%: %6d filas, tasa %.3f, lift %.2f, captura %.3f' % (100 * q, k, s.mean(), s.mean() / y.mean(), s.sum() / y.sum()))

X = tr.loc[ev]
enl = X[D1COLS[0]].notna().values if D1COLS[0] in X else None
if enl is None:
    enl = L.DF.loc[ev, D1COLS[0]].notna().values
ing = X.INGRESO.values; edad = X.EDAD.values
SEG = {
    'regla nivel 1 (ingreso cambió)': b1 == 1, 'regla nivel 2': (b2 == 1) & (b1 == 0), 'sin marca de la regla': (b1 == 0) & (b2 == 0),
    'enlazado con julio (tiene historia)': enl, 'sin historia (nuevo o huella ambigua)': ~enl,
    'edad < 30': edad < 30, 'edad 30-44': (edad >= 30) & (edad < 45), 'edad 45-59': (edad >= 45) & (edad < 60), 'edad 60+': edad >= 60,
}
qi = pd.qcut(pd.Series(ing).rank(method='first'), 3, labels=['bajo', 'medio', 'alto']).values
for t in ('bajo', 'medio', 'alto'):
    SEG['ingreso tercil ' + t] = qi == t
con = X.NROENT_DIR_CONSUMO_RCC_3M.values
SEG['sin deuda de consumo (0 entidades, 3m)'] = con == 0; SEG['con deuda de consumo'] = con > 0
print('\nAUC por segmento (agosto, con regla; TabICL y LightGBM 63h solos sin regla para comparar):')
rows = []
for nom, m in SEG.items():
    m = np.asarray(m, bool)
    rows.append(dict(segmento=nom, filas=int(m.sum()), pct=m.mean(), tasa=y[m].mean(), auc_envio35=auc(y[m], F[m]), auc_sin_regla=auc(y[m], S[m]),
                     auc_tabicl=auc(y[m], C['TabICL'][m]), auc_lgb63=auc(y[m], C['LightGBM 63h'][m]), en_top10=(dec[m] == 1).mean()))
R = pd.DataFrame(rows).set_index('segmento'); print(R.round(4).to_string()); R.to_csv(E.OUT / 'ganador_segmentos.csv')

# ---------------- B. aporte de cada componente
print('\nB. quitar un componente (pesos renormalizados), con regla:')
ref = auc3(F); print('  completo           %.5f (h0 %.5f, h1 %.5f)' % tuple(ref))
for k in W:
    w = {j: v for j, v in W.items() if j != k}; a = auc3(regla(mezcla(w)))
    print('  sin %-14s %.5f (h0 %.5f, h1 %.5f)  delta %+.5f (h1 %+.5f)' % (k, *a, a[0] - ref[0], a[2] - ref[2]))
print('  solo árboles (sin TabICL)  ver arriba; solo TabICL %.5f' % auc3(regla(C['TabICL']))[0])
dif = C['TabICL'] - np.mean([C[k] for k in W if k != 'TabICL'], 0)
for nom, m in (('TabICL mucho más alto que los árboles (+0.2 pct)', dif > 0.2), ('TabICL mucho más bajo (−0.2)', dif < -0.2), ('de acuerdo (|dif| ≤ 0.05)', np.abs(dif) <= 0.05)):
    print('  %-50s %5.1f%% filas, tasa %.3f' % (nom, 100 * m.mean(), y[m].mean()))

# ---------------- C. SHAP de un LightGBM 63h de 95 variables (receta de podar_ago.py)
raw = [c for c in cargar().columns if c not in ('ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'ANTIGUEDAD_PRIMER_DESEM_ENT')]
RAT = [c for c in d.columns if c not in raw + ['ANTIGUEDAD_PRIMER_DESEM_ENT', 'ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'MES', 'HUELLA', 'MI']]
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, E.SEL + D1COLS, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
tr = tr.join(agregar_d2(L.DF)[D2COLS].loc[tr.index])
SAL = list(salida.NUEVAS)
c95 = raw + RAT + D1COLS + D2COLS + SAL
BLOQUE = {**{v: 'original' for v in raw}, **{v: 'ratio' for v in RAT}, **{v: 'D1' for v in D1COLS}, **{v: 'D2' for v in D2COLS}, **{v: 'salida' for v in SAL}}
P = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1,
         num_threads=12, num_leaves=63, min_child_samples=100)
M = [lgb.train({**P, 'seed': s}, lgb.Dataset(tr.loc[a, c95], ya), 300) for s in (42, 7, 2026, 1, 99)]
Xe = tr.loc[ev, c95]
pl = np.mean([m.predict(Xe) for m in M], 0)
print('\nC. LightGBM 95 var. para SHAP: agosto sin regla %.5f, con regla %.5f  (%.0fs)' % (auc(y, pl), auc(y, regla(pl)), time.time() - t0))
SH = np.mean([m.predict(Xe, pred_contrib=True) for m in M], 0)[:, :-1]
imp = pd.DataFrame({'shap_abs': np.abs(SH).mean(0)}, index=c95)
imp['shap_pct'] = imp.shap_abs / imp.shap_abs.sum()
imp['bloque'] = imp.index.map(BLOQUE)
def num(v):
    """Valores como float; las categóricas, por su código (NaN si falta)."""
    c = Xe[v]
    return c.cat.codes.replace(-1, np.nan).values.astype(float) if hasattr(c, 'cat') else c.values.astype(float)


dirc = []
for j, v in enumerate(c95):
    xv = num(v); ok = ~np.isnan(xv)
    dirc.append(pd.Series(xv[ok]).corr(pd.Series(SH[ok, j]), method='spearman') if ok.sum() > 100 and np.nanstd(xv) > 0 else np.nan)
imp['direccion'] = dirc
imp['nan_pct'] = Xe.isna().mean().values
pi = pd.read_csv(E.OUT / 'podar_importancia.csv', index_col=0)
imp['perm_total_x1e4'] = 1e4 * pi.total.reindex(imp.index); imp['perm_h1_x1e4'] = 1e4 * pi.h1.reindex(imp.index)
quitar = set(open('experimentos/quitar_k65.txt', encoding='utf-8').read().split())
imp['en_las_65'] = ~imp.index.isin(quitar)
imp = imp.sort_values('shap_abs', ascending=False); imp['rank_shap'] = range(1, len(imp) + 1)
imp['rank_perm'] = imp.perm_total_x1e4.rank(ascending=False)
imp.to_csv(E.OUT / 'ganador_shap.csv')
print(imp.head(30).round(4).to_string())
print('spearman SHAP vs permutación (95 var.): %.3f' % imp.shap_abs.corr(imp.perm_total_x1e4, method='spearman'))
print('top 10 SHAP = %.1f%% del total; top 20 = %.1f%%' % (100 * imp.shap_pct.iloc[:10].sum(), 100 * imp.shap_pct.iloc[:20].sum()))
print('\npor bloque (SHAP %):'); print(imp.groupby('bloque').shap_pct.agg(['sum', 'size']).sort_values('sum', ascending=False).round(4).to_string())
print('\ndependencia: SHAP medio (log-odds) por quintil de la variable, y tasa de TARGET por quintil')
dep = []
for v in imp.index[:10]:
    j = c95.index(v); xv = num(v)
    ok = ~np.isnan(xv); q = pd.Series(np.nan, index=range(len(xv)))
    try:
        q[ok] = pd.qcut(pd.Series(xv[ok]).rank(method='first'), 5, labels=False).values
    except ValueError:
        continue
    lin = []
    for k in range(5):
        m = (q == k).values
        lin.append('Q%d [%.3g-%.3g] shap %+.2f tasa %.3f' % (k + 1, np.min(xv[m]), np.max(xv[m]), SH[m, j].mean(), y[m].mean()))
        dep.append(dict(variable=v, quintil=k + 1, desde=np.min(xv[m]), hasta=np.max(xv[m]), shap=SH[m, j].mean(), tasa=y[m].mean()))
    if (~ok).sum():
        lin.append('NaN (%d) shap %+.2f tasa %.3f' % ((~ok).sum(), SH[~ok, j].mean(), y[~ok].mean()))
        dep.append(dict(variable=v, quintil=0, desde=np.nan, hasta=np.nan, shap=SH[~ok, j].mean(), tasa=y[~ok].mean()))
    print('  %s:\n    %s' % (v, '\n    '.join(lin)))
pd.DataFrame(dep).to_csv(E.OUT / 'ganador_dependencia.csv', index=False)

# interacciones: pares con mayor SHAP de interacción en una muestra
sm = np.random.default_rng(0).choice(len(Xe), 4000, replace=False)
try:
    import shap
    ex = shap.TreeExplainer(M[0])
    I = ex.shap_interaction_values(Xe.iloc[sm])
    I = I[1] if isinstance(I, list) else I
    A = np.abs(I).mean(0); np.fill_diagonal(A, 0)
    pares = sorted(((A[i, j] * 2, c95[i], c95[j]) for i in range(len(c95)) for j in range(i + 1, len(c95))), reverse=True)[:10]
    print('\ninteracciones SHAP más fuertes (|interacción| media x2, 1 semilla, 4000 filas):')
    for val, u, w in pares:
        print('  %.4f  %s × %s' % (val, u, w))
except Exception as e:
    print('\n(interacciones omitidas: %s)' % e)

# ---------------- D. deriva agosto -> septiembre
DF = L.DF
ago, sep = DF[DF.MI == 3], DF[DF.MI == 4]


def psi(u, v, n=10):
    u = u[~np.isnan(u)]; v = v[~np.isnan(v)]
    cortes = np.unique(np.quantile(u, np.linspace(0, 1, n + 1)[1:-1]))
    pu = np.bincount(np.searchsorted(cortes, u, side='right'), minlength=len(cortes) + 1) / len(u)
    pv = np.bincount(np.searchsorted(cortes, v, side='right'), minlength=len(cortes) + 1) / len(v)
    pu, pv = np.clip(pu, 1e-4, None), np.clip(pv, 1e-4, None)
    return float(np.sum((pv - pu) * np.log(pv / pu)))


print('\nD. deriva agosto -> septiembre (PSI; <0.1 estable, 0.1-0.25 moderada, >0.25 fuerte):')
dr = []
for v in [c for c in imp.index[:25] if c in DF.columns]:
    if hasattr(ago[v], 'cat'):
        continue
    u, w = ago[v].values.astype(float), sep[v].values.astype(float)
    dr.append(dict(variable=v, psi=psi(u, w), media_ago=np.nanmean(u), media_sep=np.nanmean(w), nan_ago=np.isnan(u).mean(), nan_sep=np.isnan(w).mean()))
DR = pd.DataFrame(dr).set_index('variable'); print(DR.round(4).to_string()); DR.to_csv(E.OUT / 'ganador_deriva.csv')
e35 = pd.read_csv('envios/envio35_mix_regla.csv')
te = d[d.SET == 'test'][['ID_REGISTRO']].assign(n1=n1[d.SET == 'test'].values, n2=n2[d.SET == 'test'].values)
te = te.join(DF.loc[te.index, ['EDAD', 'INGRESO', 'NROENT_DIR_CONSUMO_RCC_3M', D1COLS[0]]])
te = te.merge(e35, on='ID_REGISTRO', how='left', validate='one_to_one')
ps = te.columns[-1]; te['top10'] = te[ps].rank(ascending=False, method='first') <= 0.1 * len(te)
print('\nseptiembre: filas %d; nivel 1 %d, nivel 2 %d; enlazadas con agosto %.3f (agosto con julio: %.3f)' % (
    len(te), te.n1.sum(), (te.n2 & ~te.n1).sum(), te[D1COLS[0]].notna().mean(), enl.mean()))
for nom, m_s, m_a in (('sin historia', te[D1COLS[0]].isna().values, ~enl), ('edad < 30', te.EDAD.values < 30, edad < 30),
                      ('edad 60+', te.EDAD.values >= 60, edad >= 60), ('sin deuda de consumo', te.NROENT_DIR_CONSUMO_RCC_3M.values == 0, con == 0)):
    print('  %-22s %% filas sep %.3f (ago %.3f) | %% del top 10%% sep %.3f (ago %.3f)' % (nom, m_s.mean(), m_a.mean(), te.top10[m_s].mean(), (dec[m_a] == 1).mean()))
print('%.0fs' % (time.time() - t0))
