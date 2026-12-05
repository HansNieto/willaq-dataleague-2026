"""Exploración de ideas de negocio con el puntaje de envio35 en agosto honesto (sáb 5 dic, mañana).
Reconstruye el puntaje como analisis/analisis_ganador.py (sección A) y mira:
  1. ¿Dónde desembolsa el cliente? (cambios en las variables _ENT del banco en t+1/t+2 vs. TARGET)
  2. Competencia: positivos y top 10% según share of wallet (SOW_ENT) y deuda en otras entidades.
  3. Propensión × riesgo: atrasos y calificación dentro del top 10%.
  4. Disparadores (eventos del mes): ingreso cambió, nueva entidad de consumo, tarjeta sube/baja, deuda sube.
  5. Valor esperado: probabilidad calibrada × ticket histórico; top 10% por probabilidad vs. por valor.
  6. Perfil (persona) del top 10% vs. base; convenio; "primer crédito" (sin deuda de consumo).
Correr desde la raíz, sin CLAVE:  python analisis/negocio_ideas.py"""
import sys, os, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E
from historia import D1COLS
from clave import clave_cliente, marca_ingreso

assert os.environ.get('CLAVE') != 'k2'
pd.set_option('display.width', 220)
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
tr = L.tr
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
b1, b2 = n1.loc[ev].values, n2.loc[ev].values
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
C = {'tab': rk(np.mean([np.load(f) for f in F8], 0)), 'cat': g('cat_todas_fsd2_completo')}
for k, cod, n in (('xgb', 'xgb', 'xgb_fsd2t_completo'), ('prof', 'prof', 'prof_fsd2t_completo'), ('l127', 'l127', 'l127_fsd2t_completo')):
    vs = [g(n)] + [rk(np.load(E.OUT / f'clave_ago_{f}.npz')[cod]) for f in ('k2', 'k2_sinmarca', 'huella_sinmarca', 'huella_d1x')]
    C[k] = rk(np.mean(vs, 0))
W = dict(xgb=1, cat=2, prof=1, l127=4, tab=6)
S = sum(W[k] * C[k] for k in W) / 14
F = rk(S) + 2 * b1 + b2
print('envio35 agosto con regla: %.5f  [esperado 0.73127]' % roc_auc_score(y, F))

X = d.loc[ev].copy()
for c in D1COLS:
    if c in L.DF: X[c] = L.DF.loc[ev, c].values
X['y'] = y; X['F'] = F
X['top10'] = pd.Series(F).rank(ascending=False, method='first').values <= round(.1 * len(y))
# probabilidad calibrada: tasa real por vigintil del puntaje (para valor esperado)
X['vig'] = pd.qcut(pd.Series(F).rank(method='first'), 20, labels=False).values
X['p'] = X.groupby('vig').y.transform('mean')
base = y.mean()

def tabla(nombre, masks):
    rows = []
    for k, m in masks.items():
        m = np.asarray(m, bool)
        rows.append(dict(grupo=k, filas=int(m.sum()), pct=m.mean(), tasa=X.y[m].mean(), lift=X.y[m].mean() / base,
                         pct_en_top10=X.top10[m].mean(), pct_de_positivos=X.y[m].sum() / X.y.sum()))
    print('\n### ' + nombre); print(pd.DataFrame(rows).set_index('grupo').round(3).to_string())

# 1. ¿dónde desembolsa? (meses 0-1 = mayo-junio, con t+1 y t+2 disponibles; huella única en su mes)
print('\n### 1. ¿El desembolso aparece en las variables del banco (_ENT)? Filas de mayo-junio con huella única')
f = pd.to_datetime(d.FECHA); mi = (f.dt.year * 12 + f.dt.month); mi = mi - mi.min()
V = ['NRO_DESEMBOLSOS_ENT_ULT60M', 'MONTO_DESEMBOLSADO_ENT', 'SALDO_VIGENTE', 'SOW_ENT', 'NRO_CREDITOS_ACTUAL_ENT', 'NROENT_DIR_CONSUMO_RCC_3M', 'SALCAP_TOT_RCC', 'PROM_INC_RCC_ULT60M']
B = d[['HUELLA', 'TARGET'] + V].assign(mi=mi.values)
B = B[~B.duplicated(['HUELLA', 'mi'], keep=False)]
for k in (1, 2):
    s = B[['HUELLA', 'mi'] + V].assign(mi=lambda t: t.mi - k).rename(columns={v: v + f'_{k}' for v in V})
    B = B.merge(s, on=['HUELLA', 'mi'], how='left')
Q = B[(B.mi <= 1) & B[V[0] + '_2'].notna() & B.TARGET.notna()]
for v in V:
    sube = (Q[v + '_2'] > Q[v + '_1']) | (Q[v + '_1'] > Q[v])
    baja = (Q[v + '_2'] < Q[v + '_1']) | (Q[v + '_1'] < Q[v])
    print('  %-30s sube en t+1 o t+2: TARGET=1 %.3f | TARGET=0 %.3f   baja: TARGET=1 %.3f | TARGET=0 %.3f' % (
        v, sube[Q.TARGET == 1].mean(), sube[Q.TARGET == 0].mean(), baja[Q.TARGET == 1].mean(), baja[Q.TARGET == 0].mean()))

# 2. competencia / share of wallet
sow = X.SOW_ENT; fuera = X.SALCAP_TOT_RCC - X.SALDO_VIGENTE
tabla('2. Share of wallet (parte de la deuda del cliente que está en el banco)', {
    'SOW <= 25%': sow <= 25, 'SOW 25-50%': (sow > 25) & (sow <= 50), 'SOW 50-75%': (sow > 50) & (sow <= 75),
    'SOW 75-99%': (sow > 75) & (sow < 99.5), 'SOW 100% (toda su deuda en el banco)': sow >= 99.5})
print('  SOW_ENT: min %.1f, mediana %.1f, max %.1f (está en %%)' % (sow.min(), sow.median(), sow.max()))
tabla('2b. Deuda en otras entidades (S/)', {'sin deuda afuera (<=0)': fuera <= 0, '0-5 mil': (fuera > 0) & (fuera <= 5e3),
    '5-20 mil': (fuera > 5e3) & (fuera <= 2e4), '>20 mil': fuera > 2e4})

# 3. riesgo
atr = X.PEOR_ATRASO_RCC; cal = X.PEOR_CALIFICACION_RCC_ULT12M.astype(str)
print('\n  valores de calificación:', cal.value_counts().head(8).to_dict())
tabla('3. Riesgo: atraso y calificación', {'sin atraso (0)': atr == 0, 'atraso 1-30 días': (atr > 0) & (atr <= 30),
    'atraso >30 días': atr > 30, 'calificación Normal 12m': cal.str.startswith('0'), 'calificación no Normal 12m': ~cal.str.startswith('0') & (cal != 'nan')})
T = X[X.top10]
print('  dentro del top 10%%: %.1f%% con algún atraso, %.1f%% con atraso > 30 días, %.1f%% calificación no Normal' % (
    100 * (T.PEOR_ATRASO_RCC > 0).mean(), 100 * (T.PEOR_ATRASO_RCC > 30).mean(), 100 * (~T.PEOR_CALIFICACION_RCC_ULT12M.astype(str).str.startswith('0')).mean()))

# 4. disparadores
D = {c: X[c] for c in D1COLS if c in X}
ev_ = {'ingreso actualizado (regla nivel 1)': b1 == 1}
if 'D1_NROENT_DIR_CONSUMO_RCC_3M' in D:
    ev_['nueva entidad de consumo (D1 > 0)'] = D['D1_NROENT_DIR_CONSUMO_RCC_3M'] > 0
    ev_['dejó una entidad de consumo (D1 < 0)'] = D['D1_NROENT_DIR_CONSUMO_RCC_3M'] < 0
if 'D1_MTOUSO_TARJETA_RCC' in D:
    ev_['uso de tarjeta subió'] = D['D1_MTOUSO_TARJETA_RCC'] > 0; ev_['uso de tarjeta bajó'] = D['D1_MTOUSO_TARJETA_RCC'] < 0
    ev_['uso de tarjeta igual'] = D['D1_MTOUSO_TARJETA_RCC'] == 0
if 'D1_SALCAP_TOT_RCC' in D:
    ev_['deuda total subió >10%'] = D['D1_SALCAP_TOT_RCC'] > .1 * (X.SALCAP_TOT_RCC - D['D1_SALCAP_TOT_RCC']).clip(lower=1)
    ev_['deuda total bajó >10%'] = D['D1_SALCAP_TOT_RCC'] < -.1 * (X.SALCAP_TOT_RCC - D['D1_SALCAP_TOT_RCC']).clip(lower=1)
if 'D1_PEOR_ATRASO_RCC' in D:
    ev_['atraso empeoró'] = D['D1_PEOR_ATRASO_RCC'] > 0
if 'D1_SOW_ENT' in D:
    ev_['share of wallet bajó'] = D['D1_SOW_ENT'] < 0; ev_['share of wallet subió'] = D['D1_SOW_ENT'] > 0
quieto = np.ones(len(X), bool)
for c in ('D1_NROENT_DIR_CONSUMO_RCC_3M', 'D1_MTOUSO_TARJETA_RCC', 'D1_SALCAP_TOT_RCC', 'D1_SOW_ENT'):
    if c in D: quieto &= (D[c] == 0).values
ev_['ningún cambio (quieto, con historia)'] = quieto
tabla('4. Disparadores: qué pasó este mes', ev_)

# 5. valor esperado con el ticket histórico
tk = X.TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL.fillna(0)
X['ve'] = X.p * tk
k = int(round(.1 * len(X)))
top_p = X.F.rank(ascending=False, method='first') <= k
top_v = X.ve.rank(ascending=False, method='first') <= k
for nom, m in (('top 10% por probabilidad', top_p), ('top 10% por valor esperado (p × ticket)', top_v)):
    print('  %-42s tasa %.3f | positivos %5d | ticket medio %7.0f | suma de tickets de los que desembolsan %.1f M' % (
        nom, X.y[m].mean(), X.y[m].sum(), tk[m].mean(), (tk[m] * X.y[m]).sum() / 1e6))
print('  ticket medio: positivos %.0f, negativos %.0f; %% con ticket 0: %.1f%%' % (tk[X.y == 1].mean(), tk[X.y == 0].mean(), 100 * (tk == 0).mean()))

# 6. persona del top 10%
cols = ['EDAD', 'INGRESO', 'NROENT_DIR_CONSUMO_RCC_3M', 'NROENT_TOT_RCC', 'MTOUSO_TARJETA_RCC', 'SALCAP_TOT_RCC', 'PROM_INC_RCC_ULT60M',
        'SALDO_CONVENIO_PROM_RCC_ULT12M', 'SOW_ENT', 'ANTIGÜEDAD_SF', 'NRO_DESEMBOLSOS_ENT_ULT60M']
dec = pd.qcut(X.F.rank(method='first', ascending=False), 10, labels=range(1, 11))
P = pd.DataFrame({'top 10%': X[X.top10][cols].median(), 'decil 5': X[dec == 5][cols].median(), 'decil 10': X[dec == 10][cols].median(),
                  'todos': X[cols].median()})
print('\n### 6. Persona: medianas'); print(P.round(2).to_string())
for c in ('GENERO', 'ESTADO_CIVIL', 'TIPO_VIVIENDA', 'NIVEL_EDUCATIVO'):
    t = pd.crosstab(X[c].astype(str), X.top10, normalize='columns').round(3)
    print('\n  %s (columna True = top 10%%)' % c); print(t.to_string())
conv = X.SALDO_CONVENIO_PROM_RCC_ULT12M
tabla('6b. Convenio (descuento por planilla)', {'sin convenio': conv.fillna(0) == 0, 'con convenio': conv.fillna(0) > 0})
sc = X.NROENT_DIR_CONSUMO_RCC_3M == 0
print('\n### 6c. Sin deuda de consumo ("primer crédito"): %d filas, tasa %.3f' % (sc.sum(), X.y[sc].mean()))
Z = X[sc]; zq = pd.qcut(Z.F.rank(method='first', ascending=False), 5, labels=range(1, 6))
print(Z.groupby(zq).y.agg(['size', 'mean']).round(3).to_string())
print('  AUC dentro del segmento %.4f' % roc_auc_score(Z.y, Z.F))
