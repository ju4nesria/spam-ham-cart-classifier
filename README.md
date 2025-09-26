# 🚀 Clasificador SPAM/HAM con Algoritmo CART

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0+-orange.svg)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Información del Proyecto

**Integrantes:**
- Juan Esteban Moya Riaño
- Maryuri Alejandra Espinoza

**Año:** 2025

**Tecnología:** Machine Learning con Scikit-Learn

## 🎯 Descripción

Este proyecto implementa un clasificador de correos electrónicos SPAM/HAM utilizando el algoritmo **CART (Classification and Regression Trees)** de la librería Scikit-Learn. El sistema está diseñado para clasificar automáticamente correos electrónicos como spam o ham (legítimos) basándose en el contenido textual de los mensajes.

## 🔬 Metodología

### 1. Preparación de Datos
- **Dataset:** `correos_clasificados.csv` con 5 columnas:
  - `email_text`: Texto original del correo
  - `label`: Etiqueta (ham/spam)
  - `clean_text`: Texto limpio y procesado
  - `prediccion`: Predicción previa
  - `score`: Puntuación numérica

- **Vectorización:** Uso de `TfidfVectorizer` con:
  - Máximo 5,000 características
  - N-gramas (1,2) para capturar contexto
  - Normalización TF-IDF

- **Codificación:** `LabelEncoder` para convertir etiquetas a valores numéricos

### 2. Modelo CART
- **Algoritmo:** `DecisionTreeClassifier` con criterio Gini
- **Configuraciones variables:**
  - `test_size`: [0.2, 0.25, 0.3]
  - `max_depth`: [None, 5, 7, 10, 15]
  - División estratificada para mantener proporción de clases

### 3. Experimentación
- **50 ejecuciones** con configuraciones aleatorias
- **Métricas evaluadas:**
  - Accuracy (Exactitud)
  - F1 Score
  - Z-Score (basado en accuracy)

## 📊 Resultados

### Métricas de Desempeño

| Métrica | Media | Desviación Estándar | Mínimo | Máximo |
|---------|-------|-------------------|--------|--------|
| **Accuracy** | 0.988 | 0.012 | 0.960 | 1.000 |
| **F1 Score** | 0.987 | 0.011 | 0.961 | 1.000 |
| **Z-Score** | 0.000 | 1.000 | -2.877 | 1.150 |

### Análisis de Variaciones

Las variaciones en los resultados se deben a:

1. **Tamaño del conjunto de prueba:** Diferentes proporciones (20%, 25%, 30%) afectan la cantidad de datos de entrenamiento
2. **Profundidad del árbol:** Valores altos pueden causar sobreajuste, valores bajos subajuste
3. **División aleatoria:** La estratificación mantiene proporciones pero introduce variabilidad natural

### Gráfica de Resultados

![Métricas de Desempeño](results_cart/cart_metrics_plot.png)

## 🛠️ Instalación y Uso

### Requisitos
```bash
pip install -r requirements.txt
```

### Ejecución
```bash
python CART.py
```

### Estructura del Proyecto
```
Cart/
├── CART.py                          # Código principal
├── correos_clasificados.csv         # Dataset
├── requirements.txt                 # Dependencias
├── README.md                       # Documentación
└── results_cart/                   # Resultados
    ├── cart_experiment_results.csv # Métricas detalladas
    ├── cart_metrics_plot.png       # Gráfica de resultados
    └── brief_report.txt            # Resumen estadístico
```

## 📈 Conclusiones

### Rendimiento General
- **Excelente precisión:** Accuracy promedio del 98.8%
- **Alto F1 Score:** 98.7% indica buen balance entre precisión y recall
- **Estabilidad:** Baja desviación estándar (1.2%) muestra consistencia

### Observaciones Clave
1. **Sobreajuste ocasional:** Algunas ejecuciones con max_depth=None alcanzan 100% accuracy
2. **Sensibilidad a hiperparámetros:** La profundidad del árbol impacta significativamente el rendimiento
3. **Robustez general:** El modelo mantiene alta precisión a pesar de las variaciones

### Recomendaciones
- Implementar validación cruzada para optimización de hiperparámetros
- Considerar técnicas de regularización para evitar sobreajuste
- Evaluar con datasets más grandes para validar generalización

## 🔧 Tecnologías Utilizadas

- **Python 3.7+**
- **Scikit-Learn:** Machine Learning
- **Pandas:** Manipulación de datos
- **NumPy:** Cálculos numéricos
- **Matplotlib:** Visualización
- **Tabulate:** Formateo de tablas

## 📝 Archivos de Salida

- `cart_experiment_results.csv`: Resultados detallados de las 50 ejecuciones
- `cart_metrics_plot.png`: Gráfica de métricas por ejecución
- `brief_report.txt`: Resumen estadístico automático

## 🤝 Contribuciones

Este proyecto fue desarrollado como parte de un curso académico. Para contribuciones o mejoras, por favor contactar a los autores.

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

---

**Desarrollado con ❤️ por Juan Esteban Moya Riaño y Maryuri Alejandra Espinoza**