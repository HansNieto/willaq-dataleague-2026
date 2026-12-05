"""Pruebas de la madrugada del vie 4 dic (agosto honesto, sobre las variables de envio29 = SEL + deltas + nuevo + psale):
  A) pesos por mes: la prueba de 'más peso a meses recientes' del 3 dic se hizo con julio 'rec' (sesgado, sin los que salen).
     Con julio 'completo' el último mes ya es un mes entero, como agosto en el final.
  B) variables de ritmo de pago (ritmo.py):
     cuota_est = SALDO_VIGENTE / MESES_PENDIENTES_MAX (cuota que falta pagar por mes)
     amort     = -D1_SALDO_VIGENTE / cuota_est (>1 prepaga, <0 le desembolsaron)
     cuota_ing = cuota_est / INGRESO (carga que se libera al terminar)
     frac_rest = MESES_PENDIENTES_MAX / plazo original en meses
     pct_rcc   = D1_SALCAP_TOT_RCC / SALCAP_TOT_RCC del mes anterior; pct_ent igual con SALDO_VIGENTE
LGB prof (63 hojas, 300) y LGB 127 (400) con 5 semillas, solos y en la mezcla tipo envio29 (xgb y cat_todas _fs, TabICL de
200k... en agosto: las 8 corridas de contexto completo). Se elige con h0 y se mira h1.
  C) ruido de etiqueta en julio completo: los que salen en agosto (ORIG ambiguo, SALE1 = 1) llevan la etiqueta original
     de 2 meses (tasa 0.599 contra 0.526-0.545 de los que salen en otros meses): peso 0.77 a sus filas lleva la tasa a ~0.536.
     Las 951 filas de julio sin SALE1 son todas 0 (sus positivos quedaron fuera como ambiguos): peso 0.
     C4/C5: julio entero con peso 0.75 (A mostró que subirlo empeora), solo o con C1+C2.
  E) esta_l2 = el cliente estaba en t-2 (NaN en mayo y junio); psale_l1 = psale del mes anterior y dpsale = su cambio.
Uso: python analisis/fe_manana.py A|B|C (o combinaciones)"""
import sys, os, time, glob; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import exp_limpio as L, experimentos as E, salida, ritmo
from historia import D1COLS

QUE = sys.argv[1] if len(sys.argv) > 1 else 'AB'
tr = L.tr.copy(); cols = E.SEL + D1COLS
idx, Y = L.filas_julio('completo'); a = idx[tr.loc[idx, 'MI'].values < 3]; ya = Y[a].astype(int).values
ev = tr.index[tr.MI == 3]; yv = tr.TARGET[ev].astype(int).values
h = pd.util.hash_pandas_object(tr.loc[ev, 'HUELLA'], index=False).values % 2
auc3 = lambda p: np.array([roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1])])
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
prob = lambda n: pd.read_parquet(E.OUT / f'{n}.parquet').p[ev].values
LP = dict(objective='binary', learning_rate=.05, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=16)
t0 = time.time()
fs = tr.index[(tr.MI < 3) & tr.SALE1.notna()]
salida.agrega(tr, cols, fs, tr.index[(tr.MI < 3) & tr.SALE1.isna()].append(ev))
ritmo.agrega(tr)
c2 = cols + salida.NUEVAS
print('variables listas  %.0fs' % (time.time() - t0), flush=True)
mi_a = tr.loc[a, 'MI'].values

t8 = rk(np.mean([np.load(f) for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f], 0))
R = {k: rk(prob(f'oofL_{k}_fs_completo')) for k in ('xgb', 'cat_todas')}
SEM = (42, 7, 2026, 1, 99)


def dos(c, w=None):
    return {k: np.mean([lgb.train({**LP, 'num_leaves': hj, 'min_child_samples': mc, 'seed': s},
                                  lgb.Dataset(tr.loc[a, c], ya, weight=w), n).predict(tr.loc[ev, c]) for s in SEM], 0)
            for k, (hj, mc, n) in (('prof', (63, 100, 300)), ('l127', (127, 60, 400)))}


mz = lambda Q: auc3((R['xgb'] + 2 * R['cat_todas'] + rk(Q['prof']) + 4 * rk(Q['l127']) + 6 * t8) / 14)
base = dos(c2); b = mz(base)
print('V0 envio29: prof %.5f, l127 %.5f, mezcla %.5f (h0 %.5f, h1 %.5f)  %.0fs' % (
    auc3(base['prof'])[0], auc3(base['l127'])[0], *b, time.time() - t0), flush=True)


def reporta(n, Q):
    r = mz(Q)
    print('%-22s prof %+.5f (h0 %+.5f, h1 %+.5f) | l127 %+.5f (h0 %+.5f, h1 %+.5f) | mezcla %+.5f (h0 %+.5f, h1 %+.5f)  %.0fs' % (
        n, *(auc3(Q['prof']) - auc3(base['prof'])), *(auc3(Q['l127']) - auc3(base['l127'])), *(r - b), time.time() - t0), flush=True)


if 'A' in QUE:
    for n, pw in (('A1 jul x1.5', (1, 1, 1.5)), ('A2 1/1.25/1.5', (1, 1.25, 1.5)), ('A3 jul x2', (1, 1, 2)), ('A4 0.75/1/1.5', (.75, 1, 1.5))):
        reporta(n, dos(c2, np.asarray(pw)[mi_a]))
if 'B' in QUE:
    reporta('B1 ritmo (6)', dos(c2 + ritmo.NUEVAS))
    reporta('B2 amort+cuota_ing', dos(c2 + ['amort', 'cuota_ing']))
    reporta('B3 pct (2)', dos(c2 + ['pct_rcc', 'pct_ent']))
if 'C' in QUE:   # ruido de etiqueta en julio 'completo' (ver docstring de la variante C)
    oj, sj = tr.loc[a, 'ORIG'].values, tr.loc[a, 'SALE1'].values
    amb = (mi_a == 2) & (oj == 'ambiguo') & (sj == 1)          # salen en agosto: etiqueta original de 2 meses (tasa 0.599)
    nan_j = (mi_a == 2) & np.isnan(sj)                           # julio sin SALE1: solo quedan los 0 (sus positivos se excluyeron)
    for n, w in (('C1 amb x0.77', np.where(amb, .77, 1.)), ('C2 sin julio NaN', np.where(nan_j, 0., 1.)),
                 ('C3 C1+C2', np.where(amb, .77, 1.) * np.where(nan_j, 0., 1.)),
                 ('C4 jul x0.75', np.where(mi_a == 2, .75, 1.)),
                 ('C5 jul x0.75 + C3', np.where(mi_a == 2, .75, 1.) * np.where(amb, .77, 1.) * np.where(nan_j, 0., 1.))):
        reporta(n, dos(c2, w))
if 'E' in QUE:   # historia de presencia y de psale (con julio 'completo'; la prueba del 3 dic de presencia usaba julio 'rec')
    k = tr[['HUELLA', 'MI', 'psale']].copy()
    u = ~k.duplicated(['HUELLA', 'MI'], keep=False)
    for lag in (1, 2):
        p = k.loc[u, ['HUELLA', 'MI', 'psale']].copy(); p['MI'] += lag; p['esta'] = 1.
        m = k[['HUELLA', 'MI']].reset_index().merge(p, on=['HUELLA', 'MI'], how='left', suffixes=('', f'_l{lag}')).set_index('index').loc[k.index]
        tr[f'psale_l{lag}'] = m['psale_l%d' % lag] if f'psale_l{lag}' in m else m['psale']
        tr[f'esta_l{lag}'] = np.where(tr.MI < lag, np.nan, m['esta'].fillna(0.).values)
    tr['dpsale'] = tr.psale - tr.psale_l1
    print('esta_l2 media %.3f (sin NaN), psale_l1 no nulo %.3f' % (np.nanmean(tr.esta_l2), tr.psale_l1.notna().mean()), flush=True)
    reporta('E1 esta_l2', dos(c2 + ['esta_l2']))
    reporta('E2 psale_l1 + dpsale', dos(c2 + ['psale_l1', 'dpsale']))
if 'G' in QUE:   # deltas extra con julio 'completo' (las pruebas del 3 dic usaban julio 'rec')
    from historia import LAG_VARS
    u = ~tr.duplicated(['HUELLA', 'MI'], keep=False)

    def delta(vs, lag, pref):
        p = tr.loc[u, ['HUELLA', 'MI'] + vs].copy(); p['MI'] += lag
        m = tr[['HUELLA', 'MI']].reset_index().merge(p, on=['HUELLA', 'MI'], how='left', suffixes=('', '_p')).set_index('index').loc[tr.index]
        for v in vs:
            tr[f'{pref}_{v}'] = tr[v] - m[v + '_p' if v + '_p' in m else v].values
        return [f'{pref}_{v}' for v in vs]
    EXTRA14 = ['SALDO_FUERA_ENT', 'DEUDA_INGRESO', 'CONSUMO_INGRESO', 'TARJ_INGRESO', 'SALDO_ENT_INGRESO', 'DEUDA_FUERA_PROP',
               'ENT_CONSUMO_PROP', 'SALDO_POR_ENT', 'TASA_MAXIMA_ACTUAL_ENT', 'TASA_MIN_ENT', 'MESES_PENDIENTES_MAX',
               'CUOTAS_RESTANTES_PROP', 'SALDO_SOBRE_DESEM', 'AVANCE_MONTO_MAX']
    g1 = delta(EXTRA14, 1, 'E1'); g2 = delta(LAG_VARS, 2, 'D2')
    print('deltas extra: no nulos E1 %.3f, D2 %.3f' % (tr[g1[0]].notna().mean(), tr[g2[0]].notna().mean()), flush=True)
    reporta('G1 D1 de 14 vars más', dos(c2 + g1))
    reporta('G2 D2 (t - t-2)', dos(c2 + g2))
