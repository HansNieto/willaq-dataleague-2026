# notebooks/

Análisis y pruebas. Se guardaron sin salidas, para no publicar filas de los datos del reto. La primera celda de cada notebook fija la raíz del repo como carpeta de trabajo y agrega `src/` al path.

| Notebook | Qué hace |
|---|---|
| `eda_reto1.ipynb` | Exploración: calidad de datos, nulos por mes y relación de cada variable con el `TARGET`. |
| `02_limpieza_seleccion.ipynb` | Limpieza y primera selección de variables. |
| `03_seleccion_xgboost.ipynb` | Selección de las 39 variables base → `models/seleccion_xgb.json`. |
| `04_xgboost_optuna.ipynb` | Búsqueda de hiperparámetros de XGBoost con Optuna → `models/envio6_xgb_optuna_params.json`. Las últimas celdas comparan contra envíos anteriores que no están en el repo. |

`analisis/` reúne los scripts de prueba con los que decidimos cada pieza del modelo: validación "agosto honesto", re-etiquetado de julio, variables, mezclas y TabICL. Se escribieron para la estructura original del proyecto. Se corren desde la raíz del repo con `src/` en el path, por ejemplo `PYTHONPATH=src python notebooks/analisis/finales_70.py`. Algunos leen salidas intermedias de `experimentos/` que primero hay que generar.
