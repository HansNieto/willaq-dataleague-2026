# plataforma/ · MVP Willaq

Interfaz web del ejecutivo comercial: lista de clientes por prioridad, ficha de cada cliente, alertas de eventos (por ejemplo, un ingreso actualizado) y planificador de la campaña. Es HTML y JavaScript, sin servidor ni instalación: se abre `index.html` en el navegador.

`index.html` carga `datos.js`, que **no está en el repo** porque se arma con los datos del reto. Para generarlo:

1. Rehaz el envío (`python src/finales_sep.py --guardadas`, ver el README principal).
2. Corre la validación de agosto con `src/exp_limpio.py`; deja `experimentos/oofL_*.parquet`.
3. Desde la raíz del repo, corre `PYTHONPATH=src python notebooks/analisis/plataforma_datos.py`. Escribe `plataforma/datos.js`.

`datos.js` queda fuera de git (`.gitignore`). No lo publiques: tiene filas del reto.
