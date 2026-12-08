# Sistema de Detección y Clasificación de Phishing en URLs mediante Machine Learning

**Materia:** Ciencia de Datos y Machine Learning (2/2026)  
**Docente:** Lic. Patricia Rodríguez Bilbao  
**Universidad:** Universidad Mayor de San Simón (UMSS) - Cochabamba, Bolivia  
**Área Asignada:** Seguridad (Ciberseguridad)  
**Grupo:** 9  
**Dataset Oficial:** PhiUSIIL Phishing URL Dataset (UCI Benchmark 2024)

---

## 1. Descripción del Proyecto

Este proyecto implementa un sistema completo para la detección, análisis y mitigación de URLs de *phishing* sobre el dataset PhiUSIIL (235,370 URLs únicas con 50 características numéricas; codificación `0 = Phishing`, `1 = Legítimo`). La solución integra las tres ramas principales del aprendizaje automático:

1. **Aprendizaje Profundo (Supervisado):** Tres redes neuronales entrenadas desde cero en TensorFlow/Keras (**MLP**, **CNN-1D** y **LSTM**), evaluadas sobre 47,074 URLs de prueba. El modelo MLP alcanzó 99.998% de exactitud, 99.995% de detección de phishing (1 FP y 0 FN).
2. **Aprendizaje No Supervisado:** Agrupamiento particional (**K-Means** con método del codo, silueta y análisis de distancias), **Clustering Jerárquico Aglomerativo** (método Ward y dendrograma), detección de anomalías por densidad (**DBSCAN** calibrado con curva k-distance) y reducción dimensional (**PCA** en 2D).
3. **Aprendizaje por Refuerzo:** Agente tabular **Q-Learning** conectado sobre las predicciones del modelo MLP y las distancias de K-Means (20 estados discretos y 3 acciones: `ALLOW`, `BLOCK` y `SANDBOX`), logrando 99.98% de decisiones seguras y 0 bloqueos injustos en el conjunto de prueba.

---

## 2. Estructura del Repositorio

```text
DSML-2-2026/
├── .gitignore                    # Exclusión de datos procesados y pesos pesados
├── .streamlit/config.toml        # Configuración de tema claro de la interfaz
├── README.md                     # Documentación principal y guía de uso
├── instrucciones.txt             # Guía rápida paso a paso en texto plano
├── requirements.txt              # Dependencias oficiales de Python
│
├── data/
│   └── phiusiil/
│       └── raw/                  # Dataset original comprimido (PhiUSIIL ZIP)
│
├── notebooks/                    # Cuadernos Jupyter por etapa y paradigma
│   ├── 01_preprocesamiento/      # Análisis Exploratorio (EDA), limpieza y Z-Score
│   ├── 02_deep_learning/         # Redes Neuronales (MLP, CNN-1D, LSTM)
│   ├── 03_no_supervisado/        # K-Means, Jerárquico Ward, DBSCAN y PCA
│   └── 04_refuerzo/              # Agente Q-Learning sobre MLP y K-Means
│
├── models/                       # Scripts modulares de entrenamiento y evaluación
│   ├── deep_learning/            # MLP, CNN-1D, LSTM y comparativa DL
│   ├── unsupervised/             # K-Means, Jerárquico Ward, DBSCAN, PCA y evaluación
│   └── reinforcement_learning/   # Agente Q-Learning sobre MLP + K-Means
│
└── src/                          # Código compartido e interfaz web
    ├── __init__.py
    ├── data_loader.py            # Descompresión automática y carga del dataset
    ├── preprocessing.py          # Limpieza, split 80/20 y estandarización Z-Score
    ├── comparativa_global.py     # Consolidación y gráfica de los 7 modelos
    └── interfaz.py               # Aplicación web interactiva en Streamlit
```

---

## 3. Instalación y Preparación del Entorno

> **Nota:** El archivo comprimido del dataset oficial (`data/phiusiil/raw/PhiUSIIL_Phishing_URL_Dataset.zip`) viene incluido en el repositorio. Los CSV procesados y los modelos entrenados (`.keras`, `.pkl`, `.joblib`) no se suben a Git por peso; al ejecutar los pasos de la sección 4 se generan automáticamente junto con sus carpetas de salida.

### 3.1 Clonar el repositorio

```bash
git clone https://github.com/jl1359/DSML-2-2026.git
cd DSML-2-2026
```

### 3.2 Crear y activar el entorno virtual (Python 3.11)

**Opción estándar (con `venv` de Python):**

```bash
python -m venv .venv
```

Activar el entorno virtual según el sistema operativo:

* **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
* **Windows (CMD):** `.venv\Scripts\activate.bat`
* **Linux / macOS:** `source .venv/bin/activate`

Instalar dependencias:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Opción alternativa (con `uv`):**

```bash
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

---

## 4. Instrucciones de Ejecución (en orden)

Ejecutar todos los comandos desde la raíz del proyecto con el entorno virtual `.venv` activado.

### 4.1 Preprocesamiento y partición 80/20

Descomprime automáticamente el ZIP oficial, elimina los 425 duplicados, divide estratificadamente en entrenamiento (188,296) y prueba (47,074) y guarda `train.csv`, `test.csv` y `scaler_zscore.pkl`:

```bash
python src/preprocessing.py
```

### 4.2 Modelos de Aprendizaje Profundo (Deep Learning)

```bash
python models/deep_learning/entrenamiento_mlp.py
python models/deep_learning/entrenamiento_cnn.py
python models/deep_learning/entrenamiento_lstm.py
python models/deep_learning/comparar_modelos_dl.py
```

### 4.3 Modelos de Aprendizaje No Supervisado

Ejecutar `kmeans_model.py` antes que `analisis_pca.py` para que el modelo K-Means ya esté guardado:

```bash
python models/unsupervised/kmeans_model.py
python models/unsupervised/clustering_jerarquico.py
python models/unsupervised/clustering_dbscan.py
python models/unsupervised/analisis_pca.py
python models/unsupervised/evaluar_clustering.py
```

### 4.4 Aprendizaje por Refuerzo (Q-Learning) y Comparativa Global

Requiere haber ejecutado previamente MLP (4.2) y K-Means (4.3):

```bash
python models/reinforcement_learning/agente_qlearning.py
python src/comparativa_global.py
```

### 4.5 Interfaz Web Interactiva (Streamlit)

**Opción rápida en Windows (doble clic):** hacer doble clic en **`INICIAR_APP.bat`** en la raíz del proyecto (crea `.venv`, instala dependencias si faltan, verifica los modelos y abre la interfaz automáticamente en el navegador).

**Opción manual desde terminal:**

```bash
streamlit run src/interfaz.py
```

La interfaz se abrirá en `http://localhost:8501` con el resumen ejecutivo, la comparativa global de los 7 modelos, pestañas por paradigma y la pestaña de **Prueba Interactiva** sobre las 47,074 URLs reales del conjunto de prueba.

### 4.6 Cuadernos Interactivos (Jupyter Notebooks - Opcional)

```bash
jupyter lab
# O bien:
jupyter notebook
```

Cuadernos disponibles en `notebooks/`:
* `notebooks/01_preprocesamiento/01_eda_limpieza_phiusiil.ipynb`
* `notebooks/02_deep_learning/01_redes_neuronales_deep_learning.ipynb`
* `notebooks/03_no_supervisado/01_clustering_anomalias.ipynb`
* `notebooks/04_refuerzo/01_aprendizaje_por_refuerzo_qlearning.ipynb`

---

## 5. Uso del Módulo de Carga de Datos en Python

El módulo `src.data_loader` descomprime automáticamente el ZIP oficial y ejecuta el preprocesamiento si las particiones todavía no existen:

```python
from src.data_loader import load_phiusiil_processed, load_phiusiil_sample

# Cargar las particiones oficiales (188,296 train / 47,074 test):
train_df, test_df = load_phiusiil_processed()

# Cargar una muestra balanceada ligera para pruebas rápidas:
sample_df = load_phiusiil_sample()
```
