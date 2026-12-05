# data/

Vacía a propósito. Copia aquí los archivos del reto (página de la competencia en Kaggle) con estos nombres:

| Archivo | Contenido |
|---|---|
| `entrenamiento.csv` | Mayo a agosto, con `TARGET`. |
| `prueba.csv` | Septiembre, sin `TARGET`. |
| `plantilla_envio.csv` | Formato del envío: `ID_REGISTRO`, `PROBABILIDAD`. |
| `diccionario.xlsx` | Opcional: diccionario de variables; solo lo usa `notebooks/eda_reto1.ipynb`. |

Los datos no están en el repositorio porque las bases de la Data League prohíben redistribuirlos o publicarlos.

Si los archivos están en otra carpeta, define la variable de entorno `DATOS_DIR` con esa ruta.

Los notebooks escriben aquí `procesado/` con archivos intermedios; `.gitignore` evita que se suban.
