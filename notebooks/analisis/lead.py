"""¿Cada TARGET(t) = 'desembolsa en t+1'? Se revisa con las variables del MISMO cliente en t+1 y t+2.
Si TARGET(t)=1, en el corte t+1 debería verse el crédito nuevo (deuda sube, desembolsos suben, etc.)."""
import sys, os; sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import experimentos as E
d = E.df.copy()
unica = ~d.duplicated(['HUELLA','MI'], keep=False)
num = [c for c in E.SEL if c not in E.CAT]
raw = ['SALCAP_TOT_RCC','NRO_DESEMBOLSOS_ENT_ULT60M','MONTO_DESEMBOLSADO_ENT','NROENT_TOT_RCC','SALDO_VIGENTE',
       'NRO_CREDITOS_ACTUAL_ENT','MESES_VIG_CREORI_MIN','NRO_CUO_PAG_MIN','NROENT_DIR_CONSUMO_RCC_3M','SALDO_CONSUMO_PROM_RCC_ULT3M']
cols = sorted(set(num + raw))
u = d.loc[unica, ['HUELLA','MI','TARGET'] + cols]
def pares(k):
    a = u.copy(); b = u.copy(); b['MI'] -= k
    p = a.merge(b, on=['HUELLA','MI'], suffixes=('', f'_n{k}'))
    for c in cols: p[f'D{k}_{c}'] = p[f'{c}_n{k}'] - p[c]
    return p
p1 = pares(1); p2 = pares(2)
nom = {0:'may',1:'jun',2:'jul',3:'ago'}
print('Señales simples: AUC de [variable en t+1 − en t] para TARGET(t)')
for c in ['SALCAP_TOT_RCC','NRO_DESEMBOLSOS_ENT_ULT60M','NROENT_TOT_RCC','MONTO_DESEMBOLSADO_ENT','SALDO_CONSUMO_PROM_RCC_ULT3M']:
    print(' %-32s' % c, ' '.join('%s→+1 %.3f' % (nom[m], roc_auc_score(g.TARGET, g[f'D1_{c}'].fillna(0))) for m, g in p1.groupby('MI') if m < 4 and g.TARGET.notna().all()))
F1 = [f'D1_{c}' for c in cols] + [f'{c}_n1' for c in cols]
P = dict(objective='binary', learning_rate=.05, num_leaves=31, min_child_samples=200, feature_fraction=.8, verbose=-1, num_threads=16, seed=0)
print('\nModelo "lead" (variables de t+1): entrenado en un mes, evaluado en los demás (AUC para TARGET(t))')
tr1 = p1[p1.MI < 4]
for mt in range(4):
    a = tr1[tr1.MI == mt]
    if a.TARGET.isna().any() or len(a) == 0: continue
    m = lgb.train(P, lgb.Dataset(a[F1], a.TARGET), 300)
    print(' entrena %s→+1:' % nom[mt], ' '.join('%s %.3f' % (nom[me], roc_auc_score(b.TARGET, m.predict(b[F1]))) for me, b in tr1.groupby('MI') if me != mt and b.TARGET.notna().all()))
print('\n¿Ayuda ver t+2? (lead de 1 vs 1+2 meses, validación cruzada dentro del mes)')
F2 = F1 + [f'D2_{c}' for c in cols] + [f'{c}_n2' for c in cols]
p12 = p1.merge(p2[['HUELLA','MI'] + [f'D2_{c}' for c in cols] + [f'{c}_n2' for c in cols]], on=['HUELLA','MI'])
from sklearn.model_selection import StratifiedKFold
for mt in (0, 1, 2):
    s = p12[p12.MI == mt].reset_index(drop=True); r = {}
    for nm, F in (('t+1', F1), ('t+1 y t+2', F2)):
        oof = np.zeros(len(s))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=0).split(s, s.TARGET):
            m = lgb.train(P, lgb.Dataset(s.loc[a, F], s.TARGET[a]), 300); oof[b] = m.predict(s.loc[b, F])
        r[nm] = roc_auc_score(s.TARGET, oof)
    print(' %s (n=%d): ' % (nom[mt], len(s)) + '  '.join('%s %.3f' % kv for kv in r.items()))
