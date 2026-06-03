# Ejercicio: Introducción a los Embeddings
# Representamos palabras como vectores numéricos y calculamos similitud coseno.
# No requiere librerías externas (solo numpy).
# Para embeddings reales usar: pip install gensim o sentence-transformers

import numpy as np

# Embeddings manuales simplificados (dimensión 4)
# Cada dimensión representa: [animal, tecnología, comida, deporte]
embeddings = {
    "perro":        np.array([1.0, 0.0, 0.0, 0.0]),
    "gato":         np.array([0.9, 0.0, 0.0, 0.0]),
    "computadora":  np.array([0.0, 1.0, 0.0, 0.0]),
    "teléfono":     np.array([0.0, 0.9, 0.0, 0.0]),
    "pizza":        np.array([0.0, 0.0, 1.0, 0.0]),
    "tacos":        np.array([0.0, 0.0, 0.9, 0.0]),
    "fútbol":       np.array([0.0, 0.0, 0.0, 1.0]),
}

def similitud_coseno(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def palabras_similares(palabra, top_n=3):
    if palabra not in embeddings:
        return []
    vec = embeddings[palabra]
    scores = [
        (otra, similitud_coseno(vec, embeddings[otra]))
        for otra in embeddings if otra != palabra
    ]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]

print("=== Similitud entre palabras (Embeddings) ===\n")
for palabra in ["perro", "computadora", "pizza"]:
    print(f"Palabras más similares a '{palabra}':")
    for vecina, score in palabras_similares(palabra):
        print(f"  {vecina}: {score:.4f}")
    print()

# Analogía vectorial: gato - perro + computadora ≈ ?
print("=== Analogía vectorial ===")
resultado = embeddings["gato"] - embeddings["perro"] + embeddings["computadora"]
scores = [(p, similitud_coseno(resultado, embeddings[p])) for p in embeddings]
scores.sort(key=lambda x: x[1], reverse=True)
print("gato - perro + computadora ≈", scores[0][0])
