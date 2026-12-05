"""Datos de la plataforma Willaq (sáb 5 dic). Escribe plataforma/datos.js (window.RADAR = {...}).
- Agosto honesto: puntaje de envio35 reconstruido (AUC 0.73127) -> tasas reales por grupo, matriz puntaje x SOW,
  eventos (disparadores), curvas de campaña, deciles, evidencia de fuga.
- Septiembre: puntaje final de envio35 (envios/envio35_mix_regla.csv) -> lista de los 68 248 clientes ordenada por
  prioridad, con probabilidad calibrada por isotónica sobre agosto (rango -> tasa real).
Solo agregados y columnas del propio archivo del reto (ID anonimizado). Correr desde la raíz, sin CLAVE:
  python analisis/plataforma_datos.py"""
import sys, os, glob, json; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.isotonic import IsotonicRegression
import exp_limpio as L, experimentos as E
from historia import D1COLS
from clave import clave_cliente, marca_ingreso

assert os.environ.get('CLAVE') != 'k2'
d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
tr = L.tr
ev = tr.index[tr.MI == 3]; y = tr.TARGET[ev].astype(int).values
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values
g = lambda n: rk(pd.read_parquet(E.OUT / f'oofL_{n}.parquet').p[ev].values)
F8 = [f for f in glob.glob(str(E.OUT / 'gpu' / 'tabicl_ago_completo_sel*_ctx0_s*.npy')) if 'rep' not in f and 'c4' not in f]
C = {'tab': rk(np.mean([np.load(f) for f in F8], 0)), 'cat': g('cat_todas_fsd2_completo')}
for k, n in (('xgb', 'xgb_fsd2t_completo'), ('prof', 'prof_fsd2t_completo'), ('l127', 'l127_fsd2t_completo')):
    vs = [g(n)] + [rk(np.load(E.OUT / f'clave_ago_{f}.npz')[k]) for f in ('k2', 'k2_sinmarca', 'huella_sinmarca', 'huella_d1x')]
    C[k] = rk(np.mean(vs, 0))
W = dict(xgb=1, cat=2, prof=1, l127=4, tab=6)
S = sum(W[k] * C[k] for k in W) / 14
FA = rk(S) + 2 * n1.loc[ev].values + n2.loc[ev].values
auc_ago = roc_auc_score(y, FA)
print('envio35 agosto con regla: %.5f  [esperado 0.73127]' % auc_ago)
base = float(y.mean())


def prep(idx, F):
    X = d.loc[idx].copy()
    for c in D1COLS:
        if c in L.DF: X[c] = L.DF.loc[idx, c].values
    X['F'] = np.asarray(F)
    X['u'] = X.F.rank(pct=True, method='first').values          # 1 = mejor
    X['pos'] = 1 - X.u                                           # 0 = mejor
    X['n1'] = n1.loc[idx].values; X['n2'] = n2.loc[idx].values
    X['sow'] = X.SOW_ENT.fillna(100).clip(0, 100)
    # deuda en otras entidades = deuda total en el sistema x (1 - share of wallet): coherente con SOW_ENT, que define los grupos
    X['fuera'] = (X.SALCAP_TOT_RCC.fillna(0) * (100 - X.sow) / 100).clip(lower=0)
    X['tk'] = X.TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL.fillna(X.TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL.median()).clip(lower=0)
    top = X.pos < .3
    X['grupo'] = np.select([(X.n1 == 1) | (X.n2 == 1), top & (X.sow < 75), top & (X.sow >= 75), X.pos < .6], [0, 1, 2, 3], 4)
    pd1 = lambda c: X[c] if c in X else pd.Series(np.nan, index=X.index)
    X['ev_tarj'] = pd1('D1_MTOUSO_TARJETA_RCC').fillna(0).ne(0)
    X['ev_ent'] = pd1('D1_NROENT_DIR_CONSUMO_RCC_3M').fillna(0).gt(0)
    dsal = pd1('D1_SALCAP_TOT_RCC')
    X['ev_deuda'] = (dsal > .1 * (X.SALCAP_TOT_RCC - dsal).clip(lower=1)).fillna(False)
    X['sinhist'] = pd1(D1COLS[0]).isna()
    X['atraso30'] = X.PEOR_ATRASO_RCC.fillna(0) > 30
    return X


A = prep(ev, FA); A['y'] = y
# calibración: los clientes de la regla del ingreso (grupo 0) toman su tasa real de agosto; el resto, isotónica rango -> tasa
# (ajustada sin ellos y con techo 0.9, para no dar 100% a la cola superior por ruido)
_r = A.grupo != 0
iso = IsotonicRegression(increasing=True, out_of_bounds='clip', y_max=.9).fit(A.u[_r], A.y[_r])
p_acel = float(A.y[~_r].mean())
cal = lambda X: np.where(X.grupo == 0, p_acel, iso.predict(X.u))

# ---------------- septiembre
te = d.index[d.SET == 'test']
s35 = pd.read_csv('envios/envio35_mix_regla.csv').set_index('ID_REGISTRO').PROBABILIDAD
B = prep(te, s35.reindex(d.loc[te, 'ID_REGISTRO']).values)
assert B.F.notna().all()
B['p'] = cal(B)
print('septiembre: %d filas; prob. media calibrada %.4f; nivel1 %d, nivel2 %d; con historia %.3f' % (
    len(B), B.p.mean(), B.n1.sum(), B.n2.sum(), 1 - B.sinhist.mean()))

GR = [dict(id='acelerar', n='Acelerar aprobación', d='Ingreso actualizado por el banco: el cliente ya está en evaluación'),
      dict(id='defender', n='Defender ya', d='Top 30% del modelo y el banco tiene menos del 75% de su deuda'),
      dict(id='ampliar', n='Ampliar', d='Top 30% del modelo y el banco ya tiene casi toda su deuda'),
      dict(id='vigilar', n='Vigilar', d='Puntaje medio (30-60%): activar solo si aparece un disparador'),
      dict(id='no', n='No contactar', d='Puntaje bajo (60-100%): necesidad de crédito baja')]
for i, gi in enumerate(GR):
    ma, mb = A.grupo == i, B.grupo == i
    gi.update(n_ago=int(ma.sum()), tasa_ago=float(A.y[ma].mean()), captura_ago=float(A.y[ma].sum() / A.y.sum()),
              n_sep=int(mb.sum()), esperados_sep=float(B.p[mb].sum()))
    if i == 1:
        gi['compra_deuda_sep'] = int((mb & (B.fuera > 2e4)).sum())
        gi['tasa_compra_deuda_ago'] = float(A.y[ma & (A.fuera > 2e4)].mean())

# matriz puntaje x SOW
PF = [('Top 10%', 0, .1), ('10–30%', .1, .3), ('30–60%', .3, .6), ('60–100%', .6, 1.01)]
SC = [('≤25%', -1, 25), ('25–50%', 25, 50), ('50–75%', 50, 75), ('75–99%', 75, 99.5), ('100%', 99.5, 101)]
M = dict(filas=[f[0] for f in PF], cols=[c[0] for c in SC], tasa=[], n_ago=[], n_sep=[], esp_sep=[])
for _, a, b in PF:
    fa = (A.pos >= a) & (A.pos < b); fb = (B.pos >= a) & (B.pos < b)
    rt, na, ns, es = [], [], [], []
    for _, lo, hi in SC:
        ca = fa & (A.sow > lo) & (A.sow <= hi); cb = fb & (B.sow > lo) & (B.sow <= hi)
        rt.append(round(float(A.y[ca].mean()), 4) if ca.sum() >= 30 else None); na.append(int(ca.sum()))
        ns.append(int(cb.sum())); es.append(round(float(B.p[cb].sum()), 1))
    M['tasa'].append(rt); M['n_ago'].append(na); M['n_sep'].append(ns); M['esp_sep'].append(es)

# share of wallet y deuda afuera (agosto)
SOW = [dict(t=c[0], n=int(((A.sow > c[1]) & (A.sow <= c[2])).sum()), tasa=float(A.y[(A.sow > c[1]) & (A.sow <= c[2])].mean())) for c in SC]
FU = [('Sin deuda afuera', -1, 0), ('Hasta S/ 5 mil', 0, 5e3), ('S/ 5–20 mil', 5e3, 2e4), ('Más de S/ 20 mil', 2e4, 1e12)]
FUERA = [dict(t=t, n=int(((A.fuera > lo) & (A.fuera <= hi)).sum()), tasa=float(A.y[(A.fuera > lo) & (A.fuera <= hi)].mean()),
              pos=float(A.y[(A.fuera > lo) & (A.fuera <= hi)].sum() / A.y.sum())) for t, lo, hi in FU]

# eventos (disparadores)
def evento(id_, n, fuente, ma, mb, nota):
    return dict(id=id_, n=n, fuente=fuente, n_ago=int(ma.sum()), tasa=float(A.y[ma].mean()), lift=float(A.y[ma].mean() / base),
                n_sep=int(mb.sum()), nota=nota)
EV = [evento('ingreso', 'Ingreso actualizado', 'interna', A.n1 == 1, B.n1 == 1, 'El banco actualizó el ingreso declarado: suele pasar al evaluar un crédito'),
      evento('tarjeta', 'Uso de tarjeta cambió', 'rcc', A.ev_tarj, B.ev_tarj, 'Subió o bajó su uso de tarjetas en el sistema'),
      evento('entidad', 'Nueva entidad de consumo', 'rcc', A.ev_ent, B.ev_ent, 'Abrió deuda de consumo en una entidad más'),
      evento('deuda', 'Deuda total subió >10%', 'rcc', A.ev_deuda, B.ev_deuda, 'Su deuda en el sistema creció más de 10% en un mes')]
quieto_a = (~A.ev_tarj) & (~A.ev_ent) & (~A.ev_deuda) & (~A.sinhist) & (A.n1 == 0)
EV_QUIETO = dict(n_ago=int(quieto_a.sum()), tasa=float(A.y[quieto_a].mean()))

# curvas de campaña (agosto): % contactado -> tasa, captura de créditos, captura de volumen
A['ve'] = cal(A) * A.tk
vol_tot = float((A.tk * A.y).sum())
CUR = dict(q=list(range(1, 101)))
for nom, key in (('prob', 'F'), ('valor', 've')):
    o = A.sort_values(key, ascending=False); yy = o.y.values; tt = o.tk.values; n = len(o)
    t_, c_, v_ = [], [], []
    for q in CUR['q']:
        k = int(round(q / 100 * n)); t_.append(round(float(yy[:k].mean()), 4)); c_.append(round(float(yy[:k].sum() / yy.sum()), 4))
        v_.append(round(float((yy[:k] * tt[:k]).sum() / vol_tot), 4))
    CUR[nom] = dict(tasa=t_, captura=c_, volumen=v_)

# deciles (agosto)
dec = pd.qcut(A.F.rank(method='first', ascending=False), 10, labels=range(1, 11))
DEC = [dict(d=int(k), tasa=float(v.mean()), lift=float(v.mean() / base)) for k, v in A.y.groupby(dec)]
cap = np.cumsum([A.y[dec == k].sum() for k in range(1, 11)]) / A.y.sum()
for i, r in enumerate(DEC): r['captura'] = float(cap[i])

# evidencia de fuga (mayo-junio, huella única, t+1 y t+2)
f = pd.to_datetime(d.FECHA); mi = (f.dt.year * 12 + f.dt.month); mi = mi - mi.min()
V = ['SALCAP_TOT_RCC', 'SALDO_VIGENTE', 'SOW_ENT', 'NROENT_TOT_RCC', 'NRO_CREDITOS_ACTUAL_ENT']
Bq = d[['HUELLA', 'TARGET'] + V].assign(mi=mi.values)
Bq = Bq[~Bq.duplicated(['HUELLA', 'mi'], keep=False)]
for k in (1, 2):
    s = Bq[['HUELLA', 'mi'] + V].assign(mi=lambda t: t.mi - k).rename(columns={v: v + f'_{k}' for v in V})
    Bq = Bq.merge(s, on=['HUELLA', 'mi'], how='left')
Q = Bq[(Bq.mi <= 1) & Bq['SALCAP_TOT_RCC_2'].notna() & Bq.TARGET.notna()]
def mov(v, sentido):
    m = ((Q[v + '_2'] > Q[v + '_1']) | (Q[v + '_1'] > Q[v])) if sentido > 0 else ((Q[v + '_2'] < Q[v + '_1']) | (Q[v + '_1'] < Q[v]))
    return dict(si=float(m[Q.TARGET == 1].mean()), no=float(m[Q.TARGET == 0].mean()))
FUGA = dict(n_pos=int((Q.TARGET == 1).sum()), n_neg=int((Q.TARGET == 0).sum()),
            deuda_sistema_sube=mov('SALCAP_TOT_RCC', 1), deuda_banco_sube=mov('SALDO_VIGENTE', 1),
            creditos_banco_suben=mov('NRO_CREDITOS_ACTUAL_ENT', 1), sow_baja=mov('SOW_ENT', -1), entidades_suben=mov('NROENT_TOT_RCC', 1))
w = d.assign(mi=mi.values)
w = w[~w.duplicated(['HUELLA', 'mi'], keep=False)].pivot_table(index='HUELLA', columns='mi', values=V + ['TARGET'])
ok = w[('TARGET', 1)].eq(1) & w[('SALCAP_TOT_RCC', 3)].notna() & w[('SALCAP_TOT_RCC', 1)].notna() & w[('TARGET', 2)].eq(0)
salto = w.loc[ok, ('SALCAP_TOT_RCC', 3)] - w.loc[ok, ('SALCAP_TOT_RCC', 2)]
h = salto[(salto > 8000) & (salto < 20000)].index[0]
FUGA['ejemplo'] = dict(meses=['Junio', 'Julio', 'Agosto'], deuda_sistema=[round(float(w.loc[h, ('SALCAP_TOT_RCC', m)]), 1) for m in (1, 2, 3)],
                       deuda_banco=[round(float(w.loc[h, ('SALDO_VIGENTE', m)]), 1) for m in (1, 2, 3)],
                       sow=[round(float(w.loc[h, ('SOW_ENT', m)]), 1) for m in (1, 2, 3)],
                       entidades=[int(w.loc[h, ('NROENT_TOT_RCC', m)]) for m in (1, 2, 3)])
for t in (1, 0):
    m = w[('TARGET', 1)].eq(t) & w[('SALCAP_TOT_RCC', 3)].notna() & w[('SALCAP_TOT_RCC', 1)].notna(); x = w[m]
    FUGA['mediana_%s' % ('si' if t else 'no')] = dict(
        n=int(m.sum()), deuda_sistema=float((x[('SALCAP_TOT_RCC', 3)] - x[('SALCAP_TOT_RCC', 1)]).median()),
        deuda_banco=float((x[('SALDO_VIGENTE', 3)] - x[('SALDO_VIGENTE', 1)]).median()), sow=float((x[('SOW_ENT', 3)] - x[('SOW_ENT', 1)]).median()))
print('fuga:', json.dumps({k: v for k, v in FUGA.items() if k != 'ejemplo'})[:400])
print('ejemplo:', FUGA['ejemplo'])

# persona (septiembre, top 10% vs. resto)
PC = [('EDAD', 'Edad', 'años'), ('INGRESO', 'Ingreso declarado', 'S/'), ('NROENT_DIR_CONSUMO_RCC_3M', 'Entidades con deuda de consumo', ''),
      ('NROENT_TOT_RCC', 'Entidades con deuda (total)', ''), ('MTOUSO_TARJETA_RCC', 'Uso de tarjetas en el sistema', 'S/'),
      ('SALCAP_TOT_RCC', 'Deuda total en el sistema', 'S/'), ('sow', 'Parte de su deuda en el banco', '%'),
      ('SALDO_CONVENIO_PROM_RCC_ULT12M', 'Deuda por convenio (planilla)', 'S/')]
t10 = B.pos < .1; b10 = B.pos >= .9
PERS = [dict(v=c, t=t, u=u, top=float(B.loc[t10, c].median()), bajo=float(B.loc[b10, c].median()), todos=float(B[c].median())) for c, t, u in PC]
cat = lambda c, m: B.loc[m, c].astype(str).value_counts(normalize=True).round(3).head(4).to_dict()
PERS_CAT = dict(estado_civil=dict(top=cat('ESTADO_CIVIL', t10), todos=cat('ESTADO_CIVIL', B.index == B.index)),
                vivienda=dict(top=cat('TIPO_VIVIENDA', t10), todos=cat('TIPO_VIVIENDA', B.index == B.index)))

# clientes de septiembre (ordenados por prioridad: grupo y luego probabilidad)
B = B.sort_values(['F'], ascending=False)
fl = (B.n1.astype(int) * 1 + B.n2.astype(int) * 2 + B.ev_tarj.astype(int) * 4 + B.ev_ent.astype(int) * 8 + B.ev_deuda.astype(int) * 16
      + B.atraso30.astype(int) * 32 + B.sinhist.astype(int) * 64 + (B.PROM_INC_RCC_ULT60M.fillna(1e9) <= 2400).astype(int) * 128
      + (B.SALDO_CONVENIO_PROM_RCC_ULT12M.fillna(0) > 0).astype(int) * 256)
ids = B.ID_REGISTRO.str.replace('DL', '', regex=False).astype(int)
CLI = dict(id=ids.tolist(), p=(B.p * 1000).round().astype(int).tolist(), g=B.grupo.astype(int).tolist(),
           sow=B.sow.round().astype(int).tolist(), fu=(B.fuera / 100).round().astype(int).tolist(),
           tk=(B.tk / 100).round().astype(int).tolist(), tj=(B.MTOUSO_TARJETA_RCC.fillna(0) / 100).round().astype(int).tolist(),
           ne=B.NROENT_DIR_CONSUMO_RCC_3M.fillna(0).astype(int).tolist(), ing=B.INGRESO.fillna(0).round().astype(int).tolist(),
           ed=B.EDAD.fillna(0).astype(int).tolist(), fl=fl.astype(int).tolist(),
           # ficha del cliente: créditos tomados con el banco (5 años) y cambios contra el mes anterior
           nd=B.NRO_DESEMBOLSOS_ENT_ULT60M.fillna(0).astype(int).tolist(),
           dtj=(B['D1_MTOUSO_TARJETA_RCC'].fillna(0) / 100).round().astype(int).tolist(),
           dsc=(B['D1_SALCAP_TOT_RCC'].fillna(0) / 100).round().astype(int).tolist(),
           sc=(B.SALCAP_TOT_RCC.fillna(0) / 100).round().astype(int).tolist())

R = dict(
    meta=dict(corte='Septiembre 2025', campana='Octubre 2025', n_sep=int(len(B)), base_ago=base, n_ago=int(len(A)), pos_ago=int(A.y.sum()),
              auc_ago=round(float(auc_ago), 5), esperados_sep=float(B.p.sum()), generado='sáb 5 dic 2026'),
    grupos=GR, matriz=M, sow=SOW, fuera=FUERA, eventos=EV, quieto=EV_QUIETO, curvas=CUR, deciles=DEC, fuga=FUGA,
    persona=PERS, persona_cat=PERS_CAT, clientes=CLI)
os.makedirs('plataforma', exist_ok=True)
js = 'window.RADAR=' + json.dumps(R, ensure_ascii=False, separators=(',', ':')) + ';\n'
open('plataforma/datos.js', 'w', encoding='utf-8').write(js)
print('plataforma/datos.js: %.2f MB' % (len(js.encode()) / 1e6))
print(json.dumps({k: R[k] for k in ('meta', 'grupos', 'eventos', 'quieto', 'sow', 'fuera')}, ensure_ascii=False, indent=0)[:4000])
print('matriz tasa', M['tasa']); print('matriz n_sep', M['n_sep'])
print('persona', json.dumps(PERS, ensure_ascii=False)[:1500])
