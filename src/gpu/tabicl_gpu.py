"""TabICL en GPU (vast.ai) sobre datos.npz (vast/exportar.py). Correr en la máquina, en la carpeta que tiene datos.npz.
Uso: python tabicl_gpu.py <modo> <variante> <contexto_por_mes> <semilla> [<semilla> ...]
  modo ago  : contexto de mayo-julio (filas de la variante), predice agosto (mismo esquema que analisis/tabicl_ctx.py)
  modo final: contexto de mayo-agosto, predice septiembre (mismo esquema que final_limpio.tabicl)
  contexto 0 = todas las filas de la variante
Variables (COLS): sel = las 39 de SEL, como los TabICL de las mezclas (por defecto); sel_d1 = SEL + 16 deltas; sel_d2 = sel_d1 +
16 deltas a 2 meses (d2.npz); todas = 77.
N_EST = miembros del ensamble de TabICL (por defecto 4, como en la laptop).
LOTE = miembros que se procesan a la vez (por defecto el de tabicl, 8); con todo el contexto usar 1-2 para no llenar la GPU.
CLASES4=1: el contexto lleva 4 clases (TARGET + 2 x SALE1, de sale1.npy = vast/exportar_sale.py) y P(T=1) = P(1) + P(3).
Salida: out/tabicl_<modo>_<variante>_<cols>_ctx<n>_s<semilla>.npy (float32, en el orden de las filas evaluadas)."""
import sys, os, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from tabicl import TabICLClassifier

D = np.load('datos.npz')
X, mi, g = D['X'], D['mi'], D['grupo']
COLS = os.environ.get('COLS', 'sel')
cols = {'sel': g == 0, 'sel_d1': g != 1, 'sel_d2': g != 1, 'todas': np.ones_like(g, bool)}[COLS]   # sel_d2 = sel_d1 + d2.npz
modo, var, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
y = D['y_' + var]
if modo == 'ago':
    tr = np.where(np.isfinite(y) & (mi < 3))[0]; ev = np.where(mi == 3)[0]
else:
    tr = np.where(np.isfinite(y) & (mi <= 3))[0]; ev = np.where(D['es_test'])[0]
Xc = np.ascontiguousarray(X[:, cols]); os.makedirs('out', exist_ok=True)
if COLS == 'sel_d2':   # + deltas a 2 meses (d2.npz = vast/exportar_d2.py), como los árboles de envio30
    Xc = np.ascontiguousarray(np.column_stack([Xc, np.load('d2.npz')['D2']]).astype('float32'))
FS = os.environ.get('FS') == '1'   # FS=1: + nuevo y psale del modo (fs.npz = vast/exportar_fs.py), como los árboles de envio29
if FS:
    F = np.load('fs.npz'); Xc = np.ascontiguousarray(np.column_stack([Xc, F['nuevo'], F['psale_' + modo]]).astype('float32'))
TROZO = int(os.environ.get('TROZO', '8192'))
N_EST = int(os.environ.get('N_EST', '4'))
SUF = '' if N_EST == 4 else f'_e{N_EST}'
LOTE = int(os.environ.get('LOTE', '8'))
AMP = False if os.environ.get('AMP') == '0' else 'auto'   # AMP=0: todo en float32 (diagnóstico de precisión)
SUF += '_fs' if FS else ''
SUF += os.environ.get('SUFIJO', '')                        # sufijo libre para no pisar corridas anteriores
C4 = os.environ.get('CLASES4') == '1'
if C4:
    SUF += '_c4'; y = y + 2 * np.nan_to_num(np.load('sale1.npy'), nan=0.0)   # NaN de y (filas fuera) se mantiene
for s in map(int, sys.argv[4:]):
    t0 = time.time(); rng = np.random.RandomState(s)
    por_mes = (tr[mi[tr] == m] for m in np.unique(mi[tr]))
    pos = np.concatenate([r if n <= 0 or len(r) <= n else rng.choice(r, n, replace=False) for r in por_mes])
    m = TabICLClassifier(n_estimators=N_EST, kv_cache=True, device='cuda', random_state=s, batch_size=LOTE,
                         use_amp=AMP).fit(Xc[pos], y[pos].astype(int))
    trozos = np.array_split(ev, max(1, int(np.ceil(len(ev) / TROZO))))
    if C4:   # columnas en el orden de m.classes_ (0..3); T=1 en las clases 1 y 3
        k = [i for i, c in enumerate(m.classes_) if int(c) % 2 == 1]
        p = np.concatenate([m.predict_proba(Xc[c])[:, k].sum(1) for c in trozos]).astype('float32')
    else:
        p = np.concatenate([m.predict_proba(Xc[c])[:, 1] for c in trozos]).astype('float32')
    etiq = {'sel_d2': 'cond2'}.get(COLS, COLS)   # 'cond2' y no 'sel_d2': los globs sel*_ctx0_s*.npy de analisis/ son el TabICL de 8 corridas
    f = f'out/tabicl_{modo}_{var}_{etiq}_ctx{n}{SUF}_s{s}.npy'; np.save(f, p)
    msg = '%s  contexto %d filas  %.0fs  GPU máx %.1f GB' % (f, len(pos), time.time() - t0, torch.cuda.max_memory_allocated() / 2**30)
    if modo == 'ago':
        yv, h = D['y_' + var][ev].astype(int), D['half'][ev]
        msg += '  AUC %.5f h0 %.5f h1 %.5f' % (roc_auc_score(yv, p), roc_auc_score(yv[h == 0], p[h == 0]), roc_auc_score(yv[h == 1], p[h == 1]))
    print(msg, flush=True)
    del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
