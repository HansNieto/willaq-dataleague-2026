"""Validación temporal con el TARGET de julio corregido (ver etiquetas.py).

Variantes de julio en ENTRENAMIENTO:
  sin_julio : julio fuera
  rec       : solo filas de julio reconstruidas (enlazadas con ago y sep), etiqueta = desembolsa en agosto
  limpio    : todas las filas de julio con etiqueta segura (rec + dado0 + dado1_ago0); fuera las ambiguas
  dado      : TARGET original (contaminado; el fold de agosto queda inflado por la filtración)
  completo  : rec + los que salen de la base en agosto (etiqueta original) + dado0 + dado1_ago0; fuera solo los
              'ambiguo' que siguen en agosto (su etiqueta original está contaminada en ~60%). 'rec' deja fuera al 29%
              de julio y al 54% de sus positivos (los que salen de la base): simulando ese filtro en junio, agosto
              baja −0.0038 con LGB y con XGB, en las dos mitades de clientes (analisis/salidas.py, salidas2.py).
Folds: jun (may->jun), jul_rec (may-jun -> filas reconstruidas de julio), ago (may-jul -> ago).
Uso: python exp_limpio.py xgb|lgb|cat[_d1] <variante> ...   (_d1 = SEL + deltas de historia.py)
Salida: experimentos/limpio_resultados.csv y experimentos/oofL_<modelo>_<variante>.parquet
"""
import sys, json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import experimentos as E
from etiquetas import target_limpio
from historia import agregar_deltas, D1COLS

OUT = E.OUT
DF = agregar_deltas(E.df)
tr = DF[DF.SET == 'train'].copy()
f = OUT / 'target_limpio.parquet'
YL = pd.read_parquet(f).TARGET_LIMPIO if f.exists() else target_limpio(E.df, E.CAT)
_, ORIG = target_limpio(E.df, E.CAT, devolver_detalle=True) if not (OUT / 'origen_julio.parquet').exists() else (None, pd.read_parquet(OUT / 'origen_julio.parquet').origen)
if not (OUT / 'origen_julio.parquet').exists():
    ORIG.rename('origen').to_frame().to_parquet(OUT / 'origen_julio.parquet')
tr['YL'] = YL.reindex(tr.index)
tr['ORIG'] = ORIG.reindex(tr.index)


def _sale_mes_siguiente(d):
    """1 si el cliente (huella única) no está en el corte siguiente, 0 si está, NaN si la huella choca en su mes."""
    uni = ~d.duplicated(['HUELLA', 'MI'], keep=False)
    esta = set(zip(d.HUELLA[uni], d.MI[uni] - 1))          # (huella, mes anterior) de cada fila única
    s = pd.Series([0.0 if (hh, m) in esta else 1.0 for hh, m in zip(d.HUELLA, d.MI)], index=d.index)
    return s.where(uni)


tr['SALE1'] = _sale_mes_siguiente(E.df).reindex(tr.index)


def filas_julio(variante):
    j = tr.MI == 2
    if variante == 'sin_julio':
        return tr.index[~j], tr.TARGET
    if variante == 'dado':
        return tr.index, tr.TARGET
    if variante == 'rec':
        keep = ~j | (tr.ORIG == 'reconstruido')
    elif variante == 'limpio':
        keep = ~j | tr.YL.notna()
    elif variante == 'completo':
        keep = ~j | tr.ORIG.isin(['reconstruido', 'dado0', 'dado1_ago0']) | ((tr.ORIG == 'ambiguo') & (tr.SALE1 == 1))
        return tr.index[keep], tr.TARGET.where(~j, tr.YL.where(tr.YL.notna(), tr.TARGET))
    else:
        raise ValueError(variante)
    y = tr.TARGET.where(~j, tr.YL)
    return tr.index[keep], y


def params(modelo):
    if modelo == 'xgb':
        return E.p_xgb_optuna()
    if modelo == 'lgb':
        return E.p_lgb_optuna()
    return {}


def correr(modelo, variante, cap=1500, cols=None):
    cols = cols or E.SEL
    idx, y = filas_julio(variante)
    res, oof = {}, pd.Series(np.nan, index=tr.index)
    rec_jul = tr.index[(tr.MI == 2) & (tr.ORIG == 'reconstruido')]
    for nombre, m_val, ev in (('jun', 1, tr.index[tr.MI == 1]), ('jul_rec', 2, rec_jul), ('ago', 3, tr.index[tr.MI == 3])):
        a = idx[tr.loc[idx, 'MI'].values < m_val]
        yv = (tr.TARGET if nombre != 'jul_rec' else tr.YL)[ev].astype(int).values
        p, it = E.entrenar(modelo, tr.loc[a, cols], y[a].astype(int).values, tr.loc[ev, cols], yv, params(modelo), cap)
        res[nombre] = (roc_auc_score(yv, p), it)
        if nombre == 'ago':
            oof[ev] = p
    return oof, res


if __name__ == '__main__':
    modelo = sys.argv[1]
    hist = modelo.endswith('_d1'); modelo = modelo.replace('_d1', '')
    rf = OUT / 'limpio_resultados.csv'
    prev = pd.read_csv(rf) if rf.exists() else pd.DataFrame()
    for v in sys.argv[2:]:
        t = time.time(); oof, r = correr(modelo, v, cols=E.SEL + D1COLS if hist else None)
        fila = dict(modelo=modelo + ('_d1' if hist else ''), variante=v, **{k: round(x[0], 5) for k, x in r.items()},
                    **{f'it_{k}': x[1] for k, x in r.items()}, seg=round(time.time() - t))
        print(json.dumps(fila), flush=True)
        oof.rename('p').to_frame().to_parquet(OUT / f"oofL_{fila['modelo']}_{v}.parquet")
        if len(prev):
            prev = prev[~((prev.modelo == fila['modelo']) & (prev.variante == v))]
        prev = pd.concat([prev, pd.DataFrame([fila])]); prev.to_csv(rf, index=False)
