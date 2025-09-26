# 📚 Metodología Detallada - Clasificador SPAM/HAM con CART

**Autores:** Juan Esteban Moya Riaño & Maryuri Alejandra Espinoza  
**Año:** 2025  
**Algoritmo:** CART (Classification and Regression Trees)

## 🎯 Objetivo del Proyecto

Desarrollar un clasificador automático de correos electrónicos que pueda distinguir entre mensajes SPAM y HAM (legítimos) utilizando el algoritmo CART implementado en Scikit-Learn, con evaluación exhaustiva mediante múltiples métricas de desempeño.

## 📊 Dataset y Preparación de Datos

### Estructura del Dataset
El dataset `correos_clasificados.csv` contiene:
- **email_text**: Texto original del correo electrónico
- **label**: Etiqueta de clasificación (ham/spam)
- **clean_text**: Texto procesado y limpio
- **prediccion**: Predicción previa del sistema
- **score**: Puntuación numérica asociada

### Procesamiento de Datos

#### 1. Carga y Normalización
```python
# Carga del dataset
df = pd.read_csv("correos_clasificados.csv")

# Normalización de columnas de etiquetas
if "label" in df.columns:
    df = df.rename(columns={"label": "label_min"})
```

#### 2. Vectorización de Texto
- **TfidfVectorizer** con configuración:
  - `max_features=5000`: Limitación a 5000 características más relevantes
  - `ngram_range=(1,2)`: Unigramas y bigramas para capturar contexto
  - Normalización TF-IDF para ponderar términos por frecuencia

#### 3. Codificación de Etiquetas
- **LabelEncoder** para convertir etiquetas categóricas a numéricas
- Mapeo: ham → 0, spam → 1

## 🌳 Algoritmo CART

### Configuración del Modelo
```python
DecisionTreeClassifier(
    criterion="gini",           # Criterio de división
    max_depth=max_depth,        # Profundidad máxima variable
    random_state=random_state   # Semilla aleatoria
)
```

### Parámetros Variables
- **test_size**: [0.2, 0.25, 0.3] - Proporción de datos para prueba
- **max_depth**: [None, 5, 7, 10, 15] - Profundidad máxima del árbol
- **random_state**: Valores aleatorios para reproducibilidad

## 🔬 Diseño Experimental

### Estrategia de Validación
- **50 ejecuciones** independientes
- **División estratificada** para mantener proporción de clases
- **Configuraciones aleatorias** de hiperparámetros

### Métricas de Evaluación

#### 1. Accuracy (Exactitud)
```python
accuracy_score(y_test, y_pred)
```
- Proporción de predicciones correctas
- Rango: [0, 1]
- Interpretación: 1.0 = 100% de precisión

#### 2. F1 Score
```python
f1_score(y_test, y_pred, average="binary")
```
- Media armónica entre precisión y recall
- Balance entre falsos positivos y falsos negativos
- Rango: [0, 1]

#### 3. Z-Score
```python
z_scores = (accuracies - acc_mean) / acc_std
```
- Desviación estandarizada respecto a la media
- Identifica ejecuciones atípicas
- Valores > 2 o < -2 indican desviaciones significativas

## 📈 Análisis de Resultados

### Estadísticas Descriptivas

| Métrica | Media | Desv. Est. | Mínimo | Máximo |
|---------|-------|------------|--------|--------|
| Accuracy | 0.988 | 0.012 | 0.960 | 1.000 |
| F1 Score | 0.987 | 0.011 | 0.961 | 1.000 |

### Interpretación de Variaciones

#### Factores que Influyen en la Variabilidad

1. **Tamaño del Conjunto de Prueba**
   - test_size=0.2: 80% entrenamiento, 20% prueba
   - test_size=0.25: 75% entrenamiento, 25% prueba  
   - test_size=0.3: 70% entrenamiento, 30% prueba
   - **Impacto**: Mayor conjunto de entrenamiento → Mejor rendimiento

2. **Profundidad del Árbol**
   - max_depth=None: Sin límite (puede sobreajustar)
   - max_depth=5: Árbol muy simple (puede subajustar)
   - max_depth=7,10,15: Profundidades intermedias
   - **Impacto**: Profundidad óptima balancea complejidad y generalización

3. **División Aleatoria de Datos**
   - Estratificación mantiene proporción de clases
   - Variabilidad natural en la composición de train/test
   - **Impacto**: Diferentes muestras pueden favorecer una clase

### Análisis de Z-Scores

- **Z > 1.5**: Ejecuciones excepcionalmente buenas
- **Z < -1.5**: Ejecuciones con rendimiento inferior
- **-1.5 ≤ Z ≤ 1.5**: Rendimiento dentro del rango normal

## 🎯 Conclusiones Técnicas

### Fortalezas del Modelo
1. **Alta Precisión**: 98.8% accuracy promedio
2. **Consistencia**: Baja desviación estándar (1.2%)
3. **Balance**: F1 score alto indica buen balance precisión-recall
4. **Robustez**: Mantiene rendimiento a pesar de variaciones

### Limitaciones Identificadas
1. **Sobreajuste Ocasional**: max_depth=None puede memorizar datos
2. **Sensibilidad a Hiperparámetros**: Rendimiento varía significativamente
3. **Dependencia del Dataset**: Resultados específicos al corpus utilizado

### Recomendaciones de Mejora
1. **Validación Cruzada**: Implementar k-fold para optimización
2. **Grid Search**: Búsqueda sistemática de hiperparámetros óptimos
3. **Regularización**: Técnicas para prevenir sobreajuste
4. **Ensemble Methods**: Combinar múltiples árboles (Random Forest)

## 🔧 Implementación Técnica

### Dependencias Principales
- **pandas**: Manipulación de datos
- **numpy**: Cálculos numéricos
- **scikit-learn**: Machine Learning
- **matplotlib**: Visualización
- **tabulate**: Formateo de resultados

### Estructura del Código
1. **Configuración**: Parámetros y rutas
2. **Preparación**: Carga y procesamiento de datos
3. **Experimentación**: Loop de 50 ejecuciones
4. **Evaluación**: Cálculo de métricas
5. **Visualización**: Generación de gráficas
6. **Reporte**: Análisis estadístico automático

## 📊 Validación y Reproducibilidad

### Semillas Aleatorias
- **RANDOM_SEED = 42**: Semilla base para reproducibilidad
- **random.randint(0, 10000)**: Variación controlada en cada ejecución

### Estratificación
- **stratify=y**: Mantiene proporción de clases en train/test
- **random_state variable**: Diferentes divisiones en cada run

### Métricas de Calidad
- **Consistencia**: Baja varianza entre ejecuciones
- **Robustez**: Rendimiento estable ante variaciones
- **Generalización**: Capacidad de clasificar datos no vistos

---

**Este documento proporciona una base sólida para la comprensión técnica del proyecto y facilita la replicación de los experimentos.**
