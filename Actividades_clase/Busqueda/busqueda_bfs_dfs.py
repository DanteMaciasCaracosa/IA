# Ejercicio: Técnicas de Búsqueda — BFS y DFS
# Grafo simple representado como diccionario de adyacencia.
# Buscamos si hay camino del nodo 'inicio' al nodo 'meta'.

from collections import deque

grafo = {
    "A": ["B", "C"],
    "B": ["D", "E"],
    "C": ["F"],
    "D": [],
    "E": ["F"],
    "F": [],
}

# --- BFS (Búsqueda en anchura) ---
def bfs(grafo, inicio, meta):
    visitados = set()
    cola = deque([[inicio]])

    while cola:
        camino = cola.popleft()
        nodo = camino[-1]

        if nodo == meta:
            return camino

        if nodo not in visitados:
            visitados.add(nodo)
            for vecino in grafo[nodo]:
                cola.append(camino + [vecino])

    return None

# --- DFS (Búsqueda en profundidad) ---
def dfs(grafo, inicio, meta, visitados=None):
    if visitados is None:
        visitados = set()

    visitados.add(inicio)

    if inicio == meta:
        return [inicio]

    for vecino in grafo[inicio]:
        if vecino not in visitados:
            resultado = dfs(grafo, vecino, meta, visitados)
            if resultado:
                return [inicio] + resultado

    return None

print("=== BFS ===")
camino = bfs(grafo, "A", "F")
print(f"Camino encontrado: {' -> '.join(camino)}")

print("\n=== DFS ===")
camino = dfs(grafo, "A", "F")
print(f"Camino encontrado: {' -> '.join(camino)}")
