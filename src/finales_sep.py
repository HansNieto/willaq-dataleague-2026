"""Finales con la regla del ingreso para el 70% privado (vie 4 dic, ~3:30 pm). Arma en septiembre las mismas variantes que
analisis/finales_70.py evalúa en agosto, todas con la regla del ingreso (clave.marca_ingreso), y las verifica:
  e33   envio31 + regla (árboles de producción, huella)       debe dar EXACTO envios/envio33_regla_ingreso.csv
  mix   promedio de los rankings de 5 versiones de cada árbol (huella, k2, k2 sin marcas, huella sin marcas, huella + D1X)
  d1x   árboles con 14 deltas más (D1X=1)
  k2 / k2sm / hsm   las otras versiones
Mezcla como recetas.py + regla_ingreso.py: ranking de cada componente, pesos xgb 1, cat 2, prof 1, l127 4, TabICL 6;
después ranking de la mezcla + 2·nivel1 + 1·nivel2, escalado a 0-1.
Árboles de septiembre (final_limpio.py completo lgb_prof_d1_fsd2t lgb127_d1_fsd2t xgb_optuna_d1_fsd2t, SEMILLAS de 10):
  huella _s10 | CLAVE=k2 _k2s10 | CLAVE=k2 SIN_MARCADAS=1 _k2sm10 | SIN_MARCADAS=1 _hsm10 | D1X=1 _d1x_s10
Correr desde la raíz del repo, SIN la variable CLAVE (escribe envios/envio35_mix_regla.csv y envio36_d1x_regla.csv):
  python src/finales_sep.py               con las predicciones que dejaron final_limpio.py y gpu/a_testL.py en experimentos/
  python src/finales_sep.py --guardadas   con las predicciones de septiembre guardadas en models/predicciones/ (sin re-entrenar)
Al final compara el SHA-256 de envio35_mix_regla.csv con el del archivo subido a Kaggle (AUC privado 0.734127)."""
import os, sys, hashlib
import numpy as np, pandas as pd
import experimentos as E
from clave import clave_cliente, marca_ingreso

assert os.environ.get('CLAVE') != 'k2', 'correr sin CLAVE'
from rutas import DATA, ENVIOS, MODELS
REF = {'envio35_mix_regla': '3530564340e70d06600cecc9e1a2d17a12ed48cfd2b2da95f0ca23330d917f21'}   # SHA-256 del CSV subido a Kaggle (AUC privado 0.734127, público 0.729171)
GUARDADAS = '--guardadas' in sys.argv
X = E.OUT; V = str(ENVIOS); os.makedirs(V, exist_ok=True); G = MODELS / 'predicciones'
pl = pd.read_csv(DATA / 'plantilla_envio.csv')
rk = lambda p: pd.Series(np.asarray(p)).rank(pct=True).values


DIF = {}


def crudo(nombre):
    """Probabilidad de septiembre de un componente, en el orden de la plantilla."""
    if GUARDADAS:
        return np.load(G / f'{nombre}.npy')
    x = pd.read_parquet(X / f'testL_completo_{nombre}.parquet')
    p = pl[['ID_REGISTRO']].merge(x, on='ID_REGISTRO', how='left', validate='one_to_one').p.values
    if (G / f'{nombre}.npy').exists():   # re-entrenado: cuánto se aleja de la predicción guardada
        DIF[nombre] = float(np.abs(p - np.load(G / f'{nombre}.npy')).max())
    return p


def leer(nombre):
    return rk(crudo(nombre))


SUF = {'e33': '_s10', 'k2': '_k2s10', 'k2sm': '_k2sm10', 'hsm': '_hsm10', 'd1x': '_d1x_s10'}
ARB = {'xgb': 'xgb_optuna_d1_fsd2t', 'prof': 'lgb_prof_d1_fsd2t', 'l127': 'lgb127_d1_fsd2t'}
A = {v: {k: leer(m + s) for k, m in ARB.items()} for v, s in SUF.items()}
A['mix'] = {k: rk(np.mean([A[v][k] for v in SUF], 0)) for k in ARB}
CAT, TAB = leer('cat_todas_d1_fsd2_s10'), leer('tabicl_270k')
mz = lambda t: (t['xgb'] + 2 * CAT + t['prof'] + 4 * t['l127'] + 6 * TAB) / 14

d = E.df
n1, n2 = marca_ingreso(d, clave_cliente(d, d.HUELLA))
te = pd.DataFrame({'ID_REGISTRO': d.ID_REGISTRO[d.SET == 'test'].values, 'n1': n1[d.SET == 'test'].values, 'n2': n2[d.SET == 'test'].values})
te = pl[['ID_REGISTRO']].merge(te, on='ID_REGISTRO', how='left', validate='one_to_one')
assert te.n1.notna().all() and len(te) == 68248
a1, a2 = te.n1.values.astype(float), te.n2.values.astype(float)


def con_regla(s):
    r = rk(s) + 2 * a1 + 1 * a2
    return (r - r.min()) / (r.max() - r.min())


S = {v: con_regla(mz(A[v])) for v in A}
col = pl.columns[1]
if DIF:
    print('re-entrenado contra models/predicciones, diferencia máxima de probabilidad por componente:')
    for k, v in DIF.items():
        print('  %-30s %.2e' % (k, v))
f33 = os.path.join(V, 'envio33_regla_ingreso.csv')   # control del proyecto original (ese envío no está en el repo)
if os.path.exists(f33):
    e33 = pd.read_csv(f33)
    assert (e33.ID_REGISTRO.values == pl.ID_REGISTRO.values).all()
    dd = np.abs(e33[col].values - S['e33']); paso = 1 / (len(dd) * 3)   # un puesto de ranking en la escala 0-1 de la regla (rango ~3)
    rho = pd.Series(e33[col].values).corr(pd.Series(S['e33']), method='spearman')
    print('control: e33 rehecho contra envio33 subido, diferencia máxima %.1e (un puesto = %.1e), filas distintas %d, spearman %.8f' % (
        dd.max(), paso, (dd > 1e-12).sum(), rho))
    # envio31 pasó por escala 0-1 y CSV antes de la regla: ahí algunas sumas casi iguales quedan empatadas y el empate se rompe distinto
    assert dd.max() <= 1.01 * paso and rho > 0.9999999, 'no reproduce envio33'
else:
    print('control contra envio33: se omite (no está envios/envio33_regla_ingreso.csv)')
AGO = {'k2': 0.99872, 'k2sm': 0.99872, 'hsm': 0.99946, 'd1x': 0.99943, 'mix': 0.99968}   # analisis/finales_70.py
for v in AGO:
    print('%-5s spearman con envio33: septiembre %.5f | agosto %.5f' % (v, pd.Series(S[v]).corr(pd.Series(S['e33']), method='spearman'), AGO[v]))
for v, nombre in (('mix', 'envio35_mix_regla'), ('d1x', 'envio36_d1x_regla')):
    out = pl[['ID_REGISTRO']].copy(); out[col] = S[v]
    assert list(out.columns) == list(pl.columns) and out[col].between(0, 1).all() and out[col].notna().all()
    top = pd.Series(S[v]).rank(ascending=False).values
    assert top[a1 == 1].max() == a1.sum(), 'el nivel 1 no quedó arriba'
    f = os.path.join(V, nombre + '.csv'); out.to_csv(f, index=False)
    h = hashlib.sha256(open(f, 'rb').read()).hexdigest()
    ok = '' if nombre not in REF else ('IGUAL al envío subido a Kaggle' if h == REF[nombre] else 'DISTINTO del envío subido a Kaggle')
    print('escrito envios/%s.csv  sha256 %s  %s' % (nombre, h, ok))
