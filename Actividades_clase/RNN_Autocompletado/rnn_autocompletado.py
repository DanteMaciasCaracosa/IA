# Ejercicio: RNN — Autocompletado de texto con Keras
# Entrenamos una RNN simple para predecir el siguiente carácter en una frase.
# Requiere: pip install tensorflow

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from tensorflow.keras.utils import to_categorical

texto = "hola mundo hola inteligencia artificial hola"

# Construir vocabulario de caracteres
chars = sorted(set(texto))
char2idx = {c: i for i, c in enumerate(chars)}
idx2char = {i: c for c, i in char2idx.items()}
vocab_size = len(chars)

# Crear secuencias de entrenamiento (longitud 4 -> predice el siguiente)
longitud = 4
X_raw, y_raw = [], []
for i in range(len(texto) - longitud):
    X_raw.append([char2idx[c] for c in texto[i:i+longitud]])
    y_raw.append(char2idx[texto[i+longitud]])

X = np.array(X_raw)
y = to_categorical(y_raw, num_classes=vocab_size)

# Reshape para RNN: (muestras, pasos de tiempo, features)
X = X.reshape(X.shape[0], longitud, 1) / vocab_size

# Modelo RNN simple
modelo = Sequential([
    SimpleRNN(32, input_shape=(longitud, 1)),
    Dense(vocab_size, activation="softmax"),
])
modelo.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
modelo.summary()

modelo.fit(X, y, epochs=100, verbose=0)
print("Entrenamiento completado.\n")

# Autocompletar: dado "hola" predice el siguiente carácter
def predecir_siguiente(semilla):
    seq = [char2idx[c] for c in semilla]
    entrada = np.array(seq).reshape(1, longitud, 1) / vocab_size
    probs = modelo.predict(entrada, verbose=0)[0]
    return idx2char[np.argmax(probs)]

semilla = "hola"
resultado = semilla
for _ in range(15):
    siguiente = predecir_siguiente(resultado[-longitud:])
    resultado += siguiente

print(f"Semilla: '{semilla}'")
print(f"Texto generado: '{resultado}'")
