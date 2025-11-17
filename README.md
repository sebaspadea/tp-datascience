# 🩺 Trabajo Práctico: Predicción de Trastornos del Sueño

Este proyecto es un Trabajo Práctico de Data Science que aplica un modelo de Machine Learning para predecir la presencia de un trastorno del sueño (`Insomnio`, `Apnea del Sueño` o `Ninguno`).

El objetivo principal es limpiar y preparar un dataset del mundo real, entrenar un modelo de **Árbol de Decisión** (`DecisionTreeClassifier`) y encontrar sus mejores hiperparámetros para lograr la predicción más precisa posible.

---

## 📊 El Dataset

Se utilizó el dataset **"Sleep Health and Lifestyle Dataset"** de Kaggle.

* **Archivo:** `Sleep_health.csv`
* **Target (Objetivo):** `Sleep Disorder` (una variable categórica con 3 clases: 'None', 'Insomnia', 'Sleep Apnea').
* **Features (Características):** Métricas de salud y estilo de vida como `Age`, `Occupation`, `Sleep Duration`, `Quality of Sleep`, `BMI Category` y `Blood Pressure`.

---

## 🛠️ Metodología

El proyecto se desarrolló siguiendo un flujo de trabajo estándar de Data Science:

### 1. Carga y Limpieza
El primer paso fue cargar los datos. Se identificó que la columna objetivo `Sleep Disorder` contenía valores nulos (`NaN`) para representar a las personas sin trastornos. Estos se reemplazaron por la etiqueta de texto **'None'** para crear una categoría clara. Además, se eliminó la columna `Person ID` por no ser predictiva.

### 2. Preprocesamiento (Feature Engineering)
El dataset contenía múltiples columnas de texto (categóricas) como `Occupation` y `Blood Pressure`. Para que el modelo matemático pudiera interpretarlas, se utilizó la técnica **`get_dummies`** (One-Hot Encoding). Esto transformó cada categoría de texto en nuevas columnas binarias (`True`/`False`).

### 3. Modelado y Optimización
Se eligió un **Árbol de Decisión (`DecisionTreeClassifier`)** por su alta interpretabilidad.

* **División:** Los datos se separaron en un 70% para entrenamiento (train) y un 30% para prueba (test).
* **Optimización:** Se utilizó `GridSearchCV` sobre el set de entrenamiento para probar sistemáticamente distintas combinaciones de hiperparámetros (`max_depth` y `min_samples_split`). Esto asegura que el modelo final no solo funcione bien con los datos que ya vio, sino que pueda generalizar a datos nuevos.

### 4. Evaluación
Finalmente, el modelo (ya optimizado) se evaluó contra el conjunto de prueba. Los resultados se midieron usando:
* **Accuracy Score:** El porcentaje de predicciones correctas.
* **Matriz de Confusión:** Un desglose visual de los aciertos y errores por cada clase.
* **Reporte de Clasificación:** Métricas detalladas (Precision, Recall, F1-Score) para cada una de las tres categorías.

Como paso final, se generó una **visualización del árbol de decisión** entrenado para poder interpretar *cómo* el modelo toma sus decisiones (ej: "Si `Quality of Sleep` < 7 y `BMI Category` es 'Obese', entonces predecir 'Sleep Apnea'").

---

## 💻 Tecnologías Utilizadas

* **Python**
* **Pandas:** Para la carga, limpieza y preprocesamiento de los datos.
* **Scikit-learn:** Para `DecisionTreeClassifier`, `train_test_split`, `GridSearchCV` y todas las métricas de evaluación.
* **Matplotlib:** Para la visualización del `plot_tree`.

## 👨‍💻 Autor

* Sebastian Spadea
