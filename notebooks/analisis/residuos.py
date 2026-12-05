"""¿Qué no está usando la mezcla? Diagnóstico de residuos como en el DataFest BCP (08_techo_y_patrones.py).
Mezcla de envio17 en agosto honesto, calibrada con isotónica cruzada por mitades de clientes. Para cada variable (o par
de variables) en bins: chi2 = suma (observados - esperados)^2 / varianza; exceso = chi2 - gl. Si la tasa real se
aparta de la esperada en algún bin, la variable (o el cruce) trae información que el modelo no usa.
Incluye variables que el modelo NO usa (las otras columnas, la etiqueta limpia del mes anterior, si se vio al cliente).
Correr desde la raíz del proyecto."""
import sys, os, itertools; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import chi2 as CHI2
from sklearn.isotonic import IsotonicRegression
import exp_limpio as L, experimentos as E
from historia import D1COLS

tr = L.tr.copy(); ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
half = (pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2)
prob = lambda f: pd.read_parquet(E.OUT / f'{f}.parquet').p[ev]
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
tab = (2 * prob('oofL_tabicl_ctx10000_s42_rec') + prob('oofL_tabicl_ctx5000_s7_rec') + prob('oofL_tabicl_ctx5000_s2026_rec')) / 4
s = (1 * rk(prob('oofL_xgb_d1x3_rec')) + 2 * rk(prob('oofL_cat_d1_rec')) + 1 * rk(prob('oofL_prof300_s10_d1_rec'))
     + 4 * rk(prob('oofL_lgb127_400_s10_d1_rec')) + 3 * rk(tab)) / 11
p = np.zeros(len(s))
for h in (0, 1):   # calibración cruzada: se ajusta en una mitad de clientes y se aplica en la otra
    iso = IsotonicRegression(out_of_bounds='clip', y_min=1e-4, y_max=1 - 1e-4).fit(s[half != h], yv[half != h])
    p[half == h] = iso.predict(s[half == h])

# candidatas: todas las columnas + deltas + etiqueta limpia del mes anterior + si el cliente se vio el mes anterior
d = tr.loc[ev].copy()
uni = ~tr.duplicated(['HUELLA', 'MI'], keep=False)
ylim = tr.TARGET.where(tr.MI != 2, tr.YL)
prev = tr.loc[uni, ['HUELLA', 'MI']].assign(L1=ylim[uni].values, VISTO=1); prev['MI'] += 1
m = d[['HUELLA', 'MI']].reset_index().merge(prev, on=['HUELLA', 'MI'], how='left').set_index('index').loc[d.index]
d['VISTO_MES_ANTERIOR'] = m.VISTO.fillna(0)
# OJO: la etiqueta limpia de julio NO sirve aquí. Julio original = desembolsa en ago O sep: si vale 0, el cliente
# tampoco desembolsó en septiembre (TARGET de agosto = 0), y los casos 'ambiguo' (sin etiqueta limpia) tienen
# TARGET de agosto = 1 por construcción. Como variable de agosto filtra la respuesta (sale "100% real" en sus bins).
fuera = {'ID_REGISTRO', 'FECHA', 'TARGET', 'SET', 'HUELLA', 'MES', 'MI', 'YL', 'ORIG'}
cand = [c for c in d.columns if c not in fuera]
usadas = set(E.SEL) | set(D1COLS)


def bins(v, q):
    v = d[v]
    if v.dtype.name == 'category' or v.nunique() <= 12:
        return v.astype(object).fillna('NA').astype(str).values
    b = pd.qcut(v.rank(method='first'), q, labels=False)
    return np.where(v.isna(), -1, b).astype(int)


def prueba(g):
    """chi2 de (observados - esperados) por bin; devuelve también el bin con más desvío (z = (O-E)/sqrt(V))."""
    t = pd.DataFrame({'g': g, 'n': 1, 'o': yv, 'e': p, 'v': p * (1 - p)}).groupby('g').sum()
    t = t[t.v > 1]
    z = (t.o - t.e) / np.sqrt(t.v); x2 = (z ** 2).sum(); gl = max(len(t) - 1, 1)
    k = z.abs().idxmax()
    return x2, gl, CHI2.sf(x2, gl), x2 - gl, 'bin %s: n %d, real %.3f vs esperado %.3f' % (k, t.n[k], t.o[k] / t.n[k], t.e[k] / t.n[k])


res = []
B = {c: bins(c, 10) for c in cand}
for c in cand:
    x2, gl, pv, ex, peor = prueba(B[c])
    res.append((c, 'sí' if c in usadas else 'NO', x2, gl, pv, ex, peor))
R = pd.DataFrame(res, columns=['variable', 'en el modelo', 'chi2', 'gl', 'p', 'exceso', 'bin con más desvío']).sort_values('exceso', ascending=False)
R['signif_bonf'] = R.p < 0.05 / len(R)
from sklearn.metrics import roc_auc_score
print('AUC mezcla envio17 en agosto honesto: %.4f (calibrada: %.4f)' % (roc_auc_score(yv, s), roc_auc_score(yv, p)))
print('\nVARIABLES: %d pruebas, %d significativas (Bonferroni)' % (len(R), R.signif_bonf.sum()))
print(R.head(15).round(4).to_string(index=False))

B5 = {c: pd.factorize(bins(c, 5))[0] for c in cand}   # códigos enteros: el cruce es a*1000 + b
res2 = []
for a, b in itertools.combinations(cand, 2):
    g = B5[a] * 1000 + B5[b]
    x2, gl, pv, ex, peor = prueba(g)
    res2.append((a, b, x2, gl, pv, ex, peor))
R2 = pd.DataFrame(res2, columns=['var1', 'var2', 'chi2', 'gl', 'p', 'exceso', 'bin con más desvío']).sort_values('exceso', ascending=False)
R2['signif_bonf'] = R2.p < 0.05 / len(R2)
print('\nPARES: %d pruebas, %d significativas (Bonferroni)' % (len(R2), R2.signif_bonf.sum()))
print(R2.head(15).round(4).to_string(index=False))
R.to_csv(E.OUT / 'residuos_variables.csv', index=False); R2.to_csv(E.OUT / 'residuos_pares.csv', index=False)
