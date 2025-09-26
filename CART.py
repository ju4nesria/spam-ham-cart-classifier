"""
CART.py
Clasificador CART (DecisionTreeClassifier) sobre dataset de SPAM/HAM.
Adaptado al CSV con 5 columnas:
1) email_text
2) label (ham/spam)
3) clean_text
4) prediccion
5) score (float)

Requisitos: pandas, numpy, scikit-learn, matplotlib, tabulate
Uso: python CART.py
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tabulate import tabulate

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Configuración
# -----------------------------
DATA_PATH = "correos_clasificados.csv"   # Ajusta al nombre/ruta de tu CSV
N_RUNS = 50
RANDOM_SEED = 42
OUTPUT_DIR = "results_cart"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# -----------------------------
# 1. Preparación de datos
# -----------------------------
df = pd.read_csv(DATA_PATH)

# Normalizar nombre de etiquetas
if "label" in df.columns:
    df = df.rename(columns={"label": "label_min"})
elif "etiqueta" in df.columns:
    df = df.rename(columns={"etiqueta": "label_min"})

if "label_min" not in df.columns:
    print("Columnas disponibles en el dataset:", df.columns)
    raise ValueError("No se encontró ninguna columna de etiqueta válida")

# Asegurar columna de texto
if "clean_text" in df.columns:
    TEXT_COL = "clean_text"
elif "email_text" in df.columns:
    TEXT_COL = "email_text"
else:
    print("Columnas disponibles en el dataset:", df.columns)
    raise ValueError("No se encontró ninguna columna válida de texto")

# Codificar etiquetas
le = LabelEncoder()
y = le.fit_transform(df["label_min"].astype(str))

# Vectorizar texto
texts = df[TEXT_COL].astype(str).tolist()
vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = vec.fit_transform(texts)

# 🔎 Mostrar distribución de clases
print("Distribución de clases en 'label_min':")
print(df["label_min"].value_counts())
print()

# -----------------------------
# 2-5. Experimentos múltiples
# -----------------------------
accuracies = []
f1_scores = []
z_scores = []
configs = []

for i in range(N_RUNS):
    # Variar configuración de train/test y profundidad
    test_size = random.choice([0.2, 0.25, 0.3])
    max_depth = random.choice([None, 5, 7, 10, 15])
    criterion = "gini"

    # División estratificada
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random.randint(0, 10000)
    )

    # 2. Creación del modelo
    clf = DecisionTreeClassifier(
        criterion=criterion, max_depth=max_depth, random_state=random.randint(0, 10000)
    )

    # 3. Entrenamiento
    clf.fit(X_train, y_train)

    # 4. Predicción
    y_pred = clf.predict(X_test)

    # 5. Métricas
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="binary")

    accuracies.append(acc)
    f1_scores.append(f1)
    configs.append({"test_size": test_size, "max_depth": max_depth})

    print(
        f"Run {i+1}/{N_RUNS}  acc={acc:.4f}  f1={f1:.4f}  "
        f"test_size={test_size}  max_depth={max_depth}"
    )

# -----------------------------
# 6. Calcular Z-score (accuracy)
# -----------------------------
accuracies = np.array(accuracies)
f1_scores = np.array(f1_scores)

acc_mean = accuracies.mean()
acc_std = accuracies.std(ddof=0) if accuracies.std(ddof=0) > 0 else 1.0
z_scores = (accuracies - acc_mean) / acc_std

# -----------------------------
# Guardar resultados en CSV
# -----------------------------
results_df = pd.DataFrame({
    "run": np.arange(1, N_RUNS+1),
    "accuracy": accuracies,
    "f1_score": f1_scores,
    "z_score_accuracy": z_scores
})
configs_df = pd.DataFrame(configs)
results_df = pd.concat([results_df, configs_df], axis=1)

csv_out = os.path.join(OUTPUT_DIR, "cart_experiment_results.csv")
results_df.to_csv(csv_out, index=False)
print(f"\nResultados guardados en: {csv_out}")

# -----------------------------
# 7. Graficar métricas (2 ejes Y)
# -----------------------------
fig, ax1 = plt.subplots(figsize=(10, 5))

x = results_df["run"]

# Eje Y izquierdo → accuracy y f1
ax1.set_xlabel("Ejecución (run)")
ax1.set_ylabel("Accuracy / F1", color="tab:blue")
ln1 = ax1.plot(x, results_df["accuracy"], "o-", color="tab:blue", label="Accuracy")
ln2 = ax1.plot(x, results_df["f1_score"], "s-", color="tab:orange", label="F1 score")
ax1.tick_params(axis="y", labelcolor="tab:blue")

# Eje Y derecho → Z-score
ax2 = ax1.twinx()
ax2.set_ylabel("Z-score (accuracy)", color="tab:green")
ln3 = ax2.plot(x, results_df["z_score_accuracy"], "^-", color="tab:green", label="Z-score")
ax2.tick_params(axis="y", labelcolor="tab:green")

# Unir leyendas
lns = ln1 + ln2 + ln3
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc="best")

plt.title("Resultados por ejecución — Decision Tree (CART)")
plt.grid(True)
plt.tight_layout()

png_out = os.path.join(OUTPUT_DIR, "cart_metrics_plot.png")
plt.savefig(png_out, dpi=150)
print(f"✅ Gráfica guardada en: {png_out}")
plt.close()


# -----------------------------
# 8. Conclusiones automáticas
# -----------------------------
print("\n📊 Resumen estadístico (accuracy):")
print(f"  media = {acc_mean:.4f}")
print(f"  std   = {acc_std:.4f}")
print(f"  min   = {accuracies.min():.4f}")
print(f"  max   = {accuracies.max():.4f}")

print("\n📊 Resumen estadístico (F1):")
print(f"  media = {f1_scores.mean():.4f}")
print(f"  std   = {f1_scores.std(ddof=0):.4f}")
print(f"  min   = {f1_scores.min():.4f}")
print(f"  max   = {f1_scores.max():.4f}")

print("\n📌 Conclusiones:")
print("- El rendimiento varía según el tamaño del conjunto de prueba y la profundidad máxima del árbol.")
print("- Una mayor profundidad puede llevar a sobreajuste: valores altos en algunos runs, bajos en otros.")
print("- El Z-score muestra qué ejecuciones están muy por encima o debajo de la media.")
print("- La estabilidad del modelo depende de la estratificación y la proporción de spam/ham en los splits.")
