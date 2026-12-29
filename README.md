# Willaq: a quién llamar primero

**Uno de los 3 equipos ganadores entre 67, [Data League 2026](https://www.linkedin.com/posts/data-league-hackathon_data-league-no-naci%C3%B3-como-una-competencia-activity-7539011529216729088-vLUD).** Equipo TwoData, Reto 1. Un modelo estima quién sacará un crédito el mes siguiente. Willaq, la web, convierte esa estimación en una lista de llamadas para el ejecutivo del banco.

| A quién se llama | De cada 100, sacan un crédito |
|---|---:|
| Al azar | 19 |
| **Al primer 10% de la lista** | **49** |

- Se midió en agosto, con un modelo entrenado solo con mayo, junio y julio.
- En la tabla privada de Kaggle quedó 2.º de 19, con un AUC de 0.734. El premio se decidió después, en una final con jurado.
- [Prueba Willaq](https://www.hansnieto.com/willaq/) con clientes inventados.

Lo que sigue es para quien quiera rehacer el resultado.

## Envío que reproduce este repositorio

| Envío en Kaggle | AUC privado | AUC público |
|---|---|---|
| `envio35_mix_regla.csv` | **0.734127** | 0.729171 |

El código rehace ese archivo **idéntico byte a byte**. Al terminar, `src/finales_sep.py` calcula el SHA-256 del CSV y lo compara con el del archivo que subimos a Kaggle:

```
sha256 de envio35_mix_regla.csv = 3530564340e70d06600cecc9e1a2d17a12ed48cfd2b2da95f0ca23330d917f21
```

Si el script imprime `IGUAL al envío subido a Kaggle`, el archivo es el mismo y su AUC privado es 0.734127.

## Qué contiene cada carpeta

| Carpeta / archivo | Contenido |
|---|---|
| `data/` | **Vacía.** Aquí van los archivos del reto: `entrenamiento.csv`, `prueba.csv` y `plantilla_envio.csv` (ver `data/README.md`). No se publican porque las bases prohíben redistribuirlos. |
| `notebooks/` | Análisis y pruebas: EDA, limpieza y selección de variables, búsqueda de hiperparámetros con Optuna. En `notebooks/analisis/` están los scripts de prueba con los que decidimos cada pieza del modelo. |
| `src/` | Preparación de datos, modelos y predicción (tabla de abajo). |
| `src/gpu/` | TabICL en GPU: exportar la matriz numérica, las 14 corridas y la unión de vuelta. |
| `models/` | Parámetros congelados y predicciones guardadas de cada componente del envío (ver `models/README.md`). |
| `plataforma/` | MVP Willaq: la interfaz web del ejecutivo (HTML + JavaScript, sin datos). |
| `requirements.txt` | Librerías y versiones exactas. |

### `src/`

| Archivo | Qué hace |
|---|---|
| `rutas.py` | Rutas del repo (`data/`, `models/`, `experimentos/`, `envios/`). |
| `features.py` | Carga `entrenamiento.csv` y `prueba.csv`, crea variables y la "huella" que identifica al cliente entre meses. |
| `clave.py` | Llave de cliente mejorada (`k2`) y la regla del ingreso (niveles 1 y 2). |
| `historia.py` | Cambios contra el mes anterior (deltas a 1 y 2 meses). |
| `etiquetas.py` | Re-etiquetado de julio: el TARGET de julio mira 2 meses (44% de sus positivos son desembolsos de septiembre). |
| `salida.py` | Variables `nuevo` y `psale` (cliente nuevo; probabilidad de que salga de la base). |
| `experimentos.py` | Arma la tabla de modelado y la validación temporal. |
| `exp_limpio.py` | Validación con julio corregido; de aquí salen las rondas guardadas en `models/limpio_resultados.csv`. |
| `final_limpio.py` | Entrena con mayo-agosto y predice septiembre (XGBoost, LightGBM, CatBoost). |
| `finales_sep.py` | Mezcla por rangos + regla del ingreso → `envios/envio35_mix_regla.csv`, con sus controles y el SHA-256. |

## El modelo

```
datos mayo-agosto (julio re-etiquetado, 270 563 filas)
   │
   ├─ 3 tipos de árbol × 5 versiones de los datos × 10 semillas = 150 modelos
   │     XGBoost (Optuna) · LightGBM 63 hojas · LightGBM 127 hojas
   │     versiones: huella · k2 · k2 sin marcadas · huella sin marcadas · d1x (+14 deltas)
   │     → por tipo de árbol: promedio de los rangos de las 5 versiones
   ├─ CatBoost, 10 semillas
   └─ TabICL (modelo fundacional, todo el contexto), 7 semillas × 2 juegos de variables = 14 corridas en GPU
   │
   ▼
S = [ 1·XGB + 2·CatBoost + 1·LGB63 + 4·LGB127 + 6·TabICL ] / 14        (todo en percentiles)
   │
   ▼
F = rango(S) + 2·[el ingreso cambió vs. el mes anterior] + 1·[cambió el mes previo]   → escala 0-1
```

Cada decisión se validó con "agosto honesto": entrenar con mayo-julio y medir el AUC en agosto, eligiendo en una mitad de los clientes y confirmando en la otra.

## Cómo correrlo, paso a paso

Todos los comandos se corren **desde la raíz del repo**. Los que llevan variables de entorno delante (`SEMILLAS=... python ...`) son de bash: Linux, macOS o Git Bash en Windows.

### 0. Entorno y datos

Python 3.13. Lo corrimos en Windows 11, en una laptop de 16 hilos y 31 GB de RAM.

```bash
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copia `entrenamiento.csv`, `prueba.csv` y `plantilla_envio.csv` del reto en `data/`. Si están en otra carpeta, define `DATOS_DIR=/ruta/a/la/carpeta`.

### 1. Ruta corta: rehacer el envío con las predicciones guardadas (~30 s)

```bash
python src/finales_sep.py --guardadas
```

Toma la predicción de septiembre de cada componente desde `models/predicciones/`, aplica la mezcla y la regla del ingreso sobre los datos de `data/` y escribe `envios/envio35_mix_regla.csv`. Debe imprimir:

```
escrito envios/envio35_mix_regla.csv  sha256 3530564340e70d06600cecc9e1a2d17a12ed48cfd2b2da95f0ca23330d917f21  IGUAL al envío subido a Kaggle
```

### 2. Ruta completa: re-entrenar todo

**a) Árboles (CPU).** Es la parte más pesada: 150 modelos de árboles y 10 CatBoost; en una laptop de 16 hilos toma algunas horas.

```bash
S=42,7,2026,1,99,123,5,11,13,17
M="lgb_prof_d1_fsd2t lgb127_d1_fsd2t xgb_optuna_d1_fsd2t"
SEMILLAS=$S SUFIJO=_s10 python src/final_limpio.py completo $M
SEMILLAS=$S SUFIJO=_s10 python src/final_limpio.py completo cat_todas_d1_fsd2
CLAVE=k2 SEMILLAS=$S SUFIJO=_k2s10 python src/final_limpio.py completo $M
CLAVE=k2 SIN_MARCADAS=1 SEMILLAS=$S SUFIJO=_k2sm10 python src/final_limpio.py completo $M
SIN_MARCADAS=1 SEMILLAS=$S SUFIJO=_hsm10 python src/final_limpio.py completo $M
D1X=1 SEMILLAS=$S SUFIJO=_d1x_s10 python src/final_limpio.py completo $M
```

Cada comando deja `experimentos/testL_completo_<modelo><sufijo>.parquet`.

**b) TabICL.** Corrió en una GPU A100 de 80 GB (vast.ai). Con 270 mil filas de contexto TabICL **no es determinista en GPU**: dos corridas con la misma semilla difieren hasta 0.0079 en probabilidad. Por eso el envío usa las 14 predicciones guardadas en `models/tabicl/`:

```bash
python src/gpu/exportar.py      # gpu/datos.npz y experimentos/vast_orden.parquet (orden de las filas de prueba)
python src/gpu/a_testL.py "models/tabicl/tabicl_final_completo_sel*_ctx0_80_s*.npy" --promedio tabicl_270k
```

Para volver a correr TabICL en GPU: sube `gpu/datos.npz`, `src/gpu/tabicl_gpu.py`, `src/gpu/instalar.sh` y `src/gpu/correr_tabicl.sh` a una máquina con 80 GB de GPU, corre `bash instalar.sh && bash correr_tabicl.sh` y usa los `out/*.npy` en lugar de `models/tabicl/`.

**c) Mezcla y regla.**

```bash
python src/finales_sep.py
```

Además del SHA-256, imprime cuánto se aleja cada componente re-entrenado de su predicción guardada en `models/predicciones/`.

### Controles que hace `finales_sep.py` antes de escribir el envío

- 68 248 filas, con los mismos `ID_REGISTRO` y en el mismo orden que la plantilla.
- Valores entre 0 y 1, sin vacíos.
- Las filas del nivel 1 de la regla quedan en los primeros puestos.
- SHA-256 del CSV contra el del envío de Kaggle.

## Reproducibilidad: qué es exacto

- **Ruta corta:** exacta. La probamos desde este repo y el CSV sale idéntico al de Kaggle (mismo SHA-256).
- **Árboles:** semillas fijas y 16 hilos fijados en el código. En otra máquina pueden cambiar los últimos decimales de algunas probabilidades (orden de las sumas en paralelo, compilación de las librerías); `finales_sep.py` muestra esa diferencia por componente.
- **TabICL:** no determinista en GPU con todo el contexto (ver arriba); el repo trae sus 14 predicciones.
- `models/limpio_resultados.csv` congela la validación de la que salen las rondas de XGBoost, para que el re-entrenamiento use las mismas.

## MVP: Willaq

`plataforma/` es la interfaz del ejecutivo: lista de clientes priorizada, ficha de cada cliente, alertas cuando cambia el ingreso y un planificador de la campaña. Es HTML y JavaScript, sin servidor. Necesita `plataforma/datos.js`, que se arma con los datos del reto (`notebooks/analisis/plataforma_datos.py`) y por eso no está en el repo. Ver `plataforma/README.md`.

## Datos

Este repositorio **no contiene datos del reto**: ni las bases, ni IDs, ni filas de clientes. `models/` solo guarda parámetros y predicciones de nuestros modelos, sin IDs.

---

Equipo **TwoData** · Data League 2026
