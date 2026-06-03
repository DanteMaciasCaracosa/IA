# Ejercicio: Árboles de Decisión
# Predecimos si una persona comprará un producto según edad y salario.
# Requiere: pip install scikit-learn matplotlib

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dataset: [edad, salario_miles], etiqueta: 1=compra, 0=no compra
datos = [
    [25, 30, 0], [30, 45, 1], [35, 60, 1], [20, 20, 0],
    [40, 80, 1], [22, 25, 0], [45, 90, 1], [28, 35, 0],
    [33, 55, 1], [50, 100, 1], [19, 18, 0], [38, 70, 1],
    [27, 32, 0], [42, 85, 1], [31, 48, 1],
]

X = [[d[0], d[1]] for d in datos]
y = [d[2] for d in datos]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Entrenar árbol de decisión
arbol = DecisionTreeClassifier(max_depth=3, random_state=0)
arbol.fit(X_train, y_train)

y_pred = arbol.predict(X_test)
print("=== Árbol de Decisión — ¿Compra o no? ===")
print(f"Exactitud: {accuracy_score(y_test, y_pred):.2%}\n")

# Mostrar estructura del árbol
reglas = export_text(arbol, feature_names=["edad", "salario"])
print("Estructura del árbol:")
print(reglas)

# Predecir casos nuevos
casos = [[26, 28], [40, 75], [22, 22]]
for caso in casos:
    pred = arbol.predict([caso])[0]
    print(f"Edad={caso[0]}, Salario={caso[1]}k -> {'Compra' if pred == 1 else 'No compra'}")
