# models/

Ninguno de estos archivos contiene filas, IDs ni variables de los datos del reto: solo parámetros y predicciones de nuestros modelos.

| Archivo | Qué es | De dónde sale |
|---|---|---|
| `seleccion_xgb.json` | Las 39 variables base del modelo (`SEL`). | `notebooks/03_seleccion_xgboost.ipynb` |
| `envio6_xgb_optuna_params.json` | Hiperparámetros de XGBoost. | `notebooks/04_xgboost_optuna.ipynb` (Optuna) |
| `lgb_optuna_params.json` | Hiperparámetros de LightGBM de Optuna. `envio35` no los usa; los usa `src/experimentos.py`. | Optuna |
| `limpio_resultados.csv` | Resultados de la validación con julio corregido. `src/final_limpio.py` toma de aquí las rondas de XGBoost. | `src/exp_limpio.py` |
| `tabicl/*.npy` | Las 14 predicciones de TabICL para septiembre (7 semillas × 2 juegos de variables), `float32`, en el orden de `experimentos/vast_orden.parquet`. | `src/gpu/correr_tabicl.sh` en una A100 de 80 GB |
| `predicciones/*.npy` | Predicción de septiembre de cada uno de los 17 componentes de `envio35`, en el orden de `data/plantilla_envio.csv`. | `src/final_limpio.py` y `src/gpu/a_testL.py` |

## Componentes de `predicciones/`

- **Árboles**, 5 versiones × 3 tipos, 10 semillas cada uno:
  - Tipos: `xgb_optuna_d1_fsd2t`, `lgb_prof_d1_fsd2t` (LightGBM de 63 hojas), `lgb127_d1_fsd2t` (LightGBM de 127 hojas).
  - Sufijos de versión: `_s10` (huella), `_k2s10` (llave k2), `_k2sm10` (k2 sin marcadas), `_hsm10` (huella sin marcadas), `_d1x_s10` (+14 deltas).
- **CatBoost:** `cat_todas_d1_fsd2_s10`, 10 semillas.
- **TabICL:** `tabicl_270k`, el promedio de los 14 archivos de `tabicl/`.

`python src/finales_sep.py --guardadas` mezcla estas predicciones y rehace el envío exacto. `python src/finales_sep.py` (sin `--guardadas`) usa en cambio las que acabas de re-entrenar y las compara con estas.

No guardamos los modelos entrenados (`.pkl`): se re-entrenan con `src/final_limpio.py`, y las predicciones guardadas bastan para verificar el envío.
