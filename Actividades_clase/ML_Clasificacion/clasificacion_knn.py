# Ejercicio: Machine Learning — Clasificación con KNN
# Clasificamos flores del dataset Iris usando K-Nearest Neighbors.
# Requiere: pip install scikit-learn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# Cargar datos
iris = load_iris()
X, y = iris.data, iris.target
nombres_clases = iris.target_names

# Dividir en entrenamiento y prueba (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Crear y entrenar el modelo KNN con k=3
modelo = KNeighborsClassifier(n_neighbors=3)
modelo.fit(X_train, y_train)

# Predicciones
y_pred = modelo.predict(X_test)

# Resultados
print("=== Clasificación de Iris con KNN ===")
print(f"Exactitud: {accuracy_score(y_test, y_pred):.2%}\n")
print(classification_report(y_test, y_pred, target_names=nombres_clases))

# Predecir una flor nueva
nueva_flor = [[5.1, 3.5, 1.4, 0.2]]
pred = modelo.predict(nueva_flor)
print(f"Flor nueva {nueva_flor[0]} -> Predicción: {nombres_clases[pred[0]]}")
