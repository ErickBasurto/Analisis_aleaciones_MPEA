# Análisis de Datos de Materiales: Aleaciones MPEA

Proyecto escolar de la asignatura **Ingeniería de Materiales** enfocado en el análisis exploratorio de datos (EDA) de **Aleaciones de Múltiples Elementos Principales (MPEA)** y **Aleaciones de Alta Entropía (HEA)**.

Se comparte de forma pública principalmente como archivo histórico, curiosidad y base para pruebas o experimentos futuros.

## ¿Qué hay en este repositorio?

- **Notebook de Python (`.ipynb`):** flujo completo en español desde la carga del archivo hasta el análisis comparativo.
- **`MPEA_dataset.csv`:** copia local del conjunto de datos original para que el notebook pueda ejecutarse sin depender de enlaces externos.

## ¿Qué se está analizando?

A partir de datos recopilados de literatura científica (2004–2019), el notebook sigue este flujo:

1. **Comprensión del dominio y estandarización:** traducción de los encabezados originales en inglés a nombres técnicos legibles en español y mapeo de categorías (`BCC`, `FCC`, `Multifásica / Otra`, métodos de procesamiento y tipos de ensayo).
2. **Exploración inicial (EDA):** revisión dimensional (`1,545` filas × `23` columnas originales), detección de `20` filas duplicadas, diagnóstico de valores nulos y visualización de la distribución por procesamiento y estructura cristalina.
3. **Limpieza e ingeniería de características:**
   - Eliminación de duplicados exactos (`1,525` registros).
   - Validación de la correlación entre densidad experimental y calculada (`r = 0.9846`, `n = 112`) para justificar el uso de la densidad calculada (disponible en el 100 % de las filas).
   - Filtrado de `1,065` ensayos válidos con límite elástico, temperatura de prueba, estructura cristalina y densidad calculada (`721` de ellos aislados a temperatura ambiente, 20–30 °C).
   - Creación de variables derivadas: **Resistencia Específica (MPa·cm³/g)** y clasificación por **Régimen Térmico**.
4. **Pregunta de ingeniería y comparativas:** estudio de cómo influyen la estructura cristalina (`BCC`, `FCC` y `Multifásica / Otra`) y la temperatura de prueba en el límite elástico, la ductilidad y la densidad, junto con las secciones de visualización e interpretación metalúrgica.

## Cómo ejecutarlo

El código está pensado para ejecutarse en **Google Colab** o **Jupyter** con Python 3 y las librerías:

```bash
pip install pandas numpy matplotlib seaborn
