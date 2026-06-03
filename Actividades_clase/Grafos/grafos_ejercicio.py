# Ejercicio: Grafos
# Representación de un grafo con lista de adyacencia.
# Incluye: grafo dirigido, no dirigido y cálculo de grado.

# --- Grafo NO dirigido ---
grafo = {
    "Madrid":   ["Barcelona", "Sevilla"],
    "Barcelona":["Madrid", "Valencia"],
    "Sevilla":  ["Madrid", "Málaga"],
    "Valencia": ["Barcelona"],
    "Málaga":   ["Sevilla"],
}

def grado(grafo, nodo):
    return len(grafo[nodo])

def vecinos(grafo, nodo):
    return grafo[nodo]

print("=== Grafo de ciudades (no dirigido) ===")
for ciudad in grafo:
    print(f"{ciudad}: vecinos={vecinos(grafo, ciudad)}, grado={grado(grafo, ciudad)}")

# --- Recorrido BFS para encontrar todos los nodos conectados ---
from collections import deque

def componente_conexa(grafo, inicio):
    visitados = []
    cola = deque([inicio])
    vistos = {inicio}
    while cola:
        nodo = cola.popleft()
        visitados.append(nodo)
        for vecino in grafo[nodo]:
            if vecino not in vistos:
                vistos.add(vecino)
                cola.append(vecino)
    return visitados

print("\nRecorrido desde Madrid:", componente_conexa(grafo, "Madrid"))

# --- Grafo DIRIGIDO (pesos de vuelos en horas) ---
print("\n=== Grafo dirigido con pesos ===")
vuelos = {
    "CDMX":    [("Guadalajara", 1), ("Cancún", 2)],
    "Guadalajara": [("CDMX", 1)],
    "Cancún":  [("Miami", 3)],
    "Miami":   [],
}

for origen, destinos in vuelos.items():
    for destino, horas in destinos:
        print(f"  {origen} -> {destino}: {horas}h")
