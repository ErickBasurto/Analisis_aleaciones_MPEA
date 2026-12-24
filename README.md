# MPEA Lab — Informática de Materiales y Análisis de Aleaciones de Alta Entropía

¡Bienvenido/a a este repositorio! Lo que nació como un proyecto escolar de la asignatura **Ingeniería de Materiales** evolucionó aquí hacia una plataforma completa de **Informática de Materiales (*Materials Informatics*)** para explorar, entender y diseñar **Aleaciones de Múltiples Elementos Principales (MPEAs)** y **Aleaciones de Alta Entropía (HEAs)**.

Combina un **notebook científico de alta profundidad metalúrgica**, un **motor modular en Python** que calcula descriptores termodinámicos de Hume-Rothery a partir de fórmulas químicas, **modelos predictivos de Machine Learning** validados sin fuga de datos y una **aplicación web interactiva (`MPEA Lab`)** con mapas de Ashby, fronteras de Pareto y un diseñador virtual con tabla periódica.

---

## ¿Qué vas a encontrar en este repositorio?

```text
Analisis_aleaciones_MPEA/
├── MPEA_dataset.csv               # Dataset original intacto (Borg et al., Citrine Informatics)
├── Proyecto1_Materiales.ipynb     # Notebook principal modernizado, ampliado y ejecutado
├── app.py                         # Servidor local y API REST para lanzar MPEA Lab
├── requirements.txt               # Dependencias científicas de Python
├── src/
│   ├── elemental_data.py          # Propiedades físicas y entalpías Miedema de 30 elementos
│   ├── mpea_analytics.py          # Parser estequiométrico, Hume-Rothery, estadística y Pareto
│   └── ml_models.py               # Modelos ExtraTrees/RandomForest con validación GroupKFold
├── scripts/
│   └── build_artifacts.py         # Script reproducible para generar datos enriquecidos y bundle web
├── data/
│   ├── mpea_enriched.csv          # 1,525 aleaciones enriquecidas con 23 variables físico-químicas nuevas
│   └── ml_evaluation_summary.json # Métricas de validación cruzada y pruebas de Kruskal-Wallis
├── web/
│   ├── index.html                 # Interfaz web interactiva MPEA Lab (modo oscuro y claro)
│   ├── styles.css                 # Diseño visual de laboratorio científico
│   ├── app.js                     # Motor gráfico HTML5 Canvas Retina + inferencia híbrida
│   └── data/mpea_bundle.js        # Paquete autónomo para funcionar incluso offline o sin backend
└── tests/
    └── test_mpea_suite.py         # Suite de pruebas automatizadas con pytest
```

---

## ¿Qué se mejoró y agregó?

1. **Integridad total y compatibilidad moderna:**
   - El archivo original `MPEA_dataset.csv` (`1,545` filas × `23` columnas) se conserva **100 % intacto** como fuente primaria de solo lectura.
   - Todo el código fue actualizado y probado sobre **Python 3.14**, **Pandas 3.0** y **Seaborn 0.13+**, corrigiendo tipos de cadena nativos y sintaxis moderna de visualización.
2. **Termodinámica computacional y física de Hume-Rothery desde la fórmula química:**
   - En lugar de tratar `FORMULA` solo como texto, construimos un parser estequiométrico que descompone las **630 fórmulas químicas únicas** (`30` elementos químicos) y calcula automáticamente:
     - Entropía configuracional de mezcla ($\Delta S_{\text{mix}}$).
     - Concentración de Electrones de Valencia ($\text{VEC}$, regla electrónica de Guo *et al.*).
     - Distorsión reticular por diferencia de radio atómico ($\delta_r$).
     - Entalpía de mezcla química ($\Delta H_{\text{mix}}$, modelo de Miedema / Takeuchi-Inoue) y parámetro $\Omega$ (mapa de Zhang–Yang).
     - Punto de fusión teórico ($T_m$), **Temperatura Homóloga ($T/T_m$)** y densidad teórica por regla de las mezclas (validada con **$r = 0.9999$** contra Citrine Informatics).
3. **Estadística inferencial y selección de materiales de ingeniería:**
   - Pruebas no paramétricas de **Kruskal-Wallis** ($p = 1.85 \times 10^{-43}$ a temperatura ambiente) y comparaciones pareadas de **Mann-Whitney U** con corrección de **Holm-Bonferroni** y tamaño del efecto.
   - **Mapas de Ashby** comparando las MPEAs contra aleaciones comerciales reales (*Ti-6Al-4V, Inconel 718, Acero Inoxidable 316L, Acero Maraging C300 y Aluminio 7075-T6*).
   - Detección exacta de la **Frontera Matemática de Pareto** para optimizar resistencia específica ($\sigma_y/\rho$) frente a ductilidad.
4. **Machine Learning riguroso sin fuga composicional (`GroupKFold`):**
   - Evaluamos los modelos agrupando estrictamente por fórmula química (`GroupKFold`) para medir capacidad real de descubrimiento en composiciones inéditas:
     - **Clasificación de estructura cristalina (`BCC`, `FCC`, `Multifásica`):** Sube del **$61.8\\%$** (regla unidimensional de Guo) al **$77.8\\%$** en fórmulas nunca vistas (**$87.6\\%$** en validación estratificada).
     - **Predicción de Límite Elástico ($\sigma_y$):** Alcanza **$R^2 = 0.722$** en fórmulas inéditas (**$R^2 = 0.811$** en interpolación térmica), revelando de forma autónoma a la **Temperatura Homóloga ($T/T_m$)** como la variable física más determinante del comportamiento mecánico.
5. **Aplicación web interactiva `MPEA Lab`:**
   - Cinco módulos visuales: **Atlas de Ashby y Termomecánica**, **Física de Hume-Rothery**, **Frontera de Pareto + Comparador Radar + Catálogo exportable a CSV**, **Diseñador Virtual con Tabla Periódica Interactiva + IA** y **Panel de Validación ML**.
   - Funciona tanto conectada en vivo al motor Python (`python app.py`) como en modo estático autónomo (abriendo `web/index.html` directamente en el navegador o publicándola en GitHub Pages).

---

## Cómo correrlo en tu computadora

### 1. Instalar dependencias

Necesitas **Python 3.10 o superior** (probado hasta Python 3.14):

```bash
pip install -r requirements.txt
```

### 2. Lanzar la aplicación web interactiva (`MPEA Lab`)

Desde la raíz del repositorio ejecuta:

```bash
python app.py
```

Esto levanta el servidor local con el motor `scikit-learn` en `http://127.0.0.1:8000` y abre automáticamente la interfaz en tu navegador.
*(Tip: si solo quieres abrir la interfaz rápido sin consola, también puedes abrir `web/index.html` directamente con doble clic gracias a su motor autónomo integrado).*

### 3. Explorar o volver a ejecutar el Notebook

Puedes abrir `Proyecto1_Materiales.ipynb` en **VS Code**, **Jupyter Lab/Notebook** o directamente en **Google Colab** (incluye sincronización automática de los módulos `src/` si lo corres en la nube).

### 4. Regenerar artefactos y correr las pruebas automatizadas

Si modificas algún parámetro físico o modelo, puedes reconstruir los datos enriquecidos y verificar toda la suite con:

```bash
python scripts/build_artifacts.py
pytest -v
```

---

## Origen de los datos

El archivo `MPEA_dataset.csv` proviene de la base de datos pública recopilada de 265 artículos científicos (2004–2019) por **Citrine Informatics**:

> C. K. H. Borg, C. Frey, J. Moh, T. M. Pollock, S. Gorsse, D. B. Miracle, O. N. Senkov, B. Meredig y J. E. Saal, *"Expanded dataset of mechanical properties and observed phases of multi-principal element alloys"*, **Scientific Data**, vol. 7, art. 430, 2020. DOI: [10.1038/s41597-020-00768-9](https://doi.org/10.1038/s41597-020-00768-9)

---

## Créditos

- **Autor:** **Erick Basurto** *(con reconocimiento a Guadalupe Coronel Reveles como coautora de la entrega académica original del curso de Ingeniería de Materiales)*.
- **Asistencia de Ingeniería e IA:** Desarrollado y potenciado con **Google Antigravity (v2.43.0)** impulsado por **Gemini Carbon High**.
