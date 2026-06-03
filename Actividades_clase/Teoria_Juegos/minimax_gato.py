# Ejercicio: Teoría de Juegos — Minimax en Gato (Tic-Tac-Toe)
# El algoritmo Minimax decide el mejor movimiento para la IA (O).
# El jugador humano es X, la IA es O.

import math

def imprimir_tablero(tablero):
    for fila in [tablero[:3], tablero[3:6], tablero[6:]]:
        print(" | ".join(c if c != "" else "_" for c in fila))
    print()

def hay_ganador(tablero, jugador):
    lineas = [
        [0,1,2],[3,4,5],[6,7,8],  # filas
        [0,3,6],[1,4,7],[2,5,8],  # columnas
        [0,4,8],[2,4,6],          # diagonales
    ]
    return any(all(tablero[i] == jugador for i in linea) for linea in lineas)

def minimax(tablero, es_maximizador):
    if hay_ganador(tablero, "O"):
        return 1
    if hay_ganador(tablero, "X"):
        return -1
    if all(c != "" for c in tablero):
        return 0

    if es_maximizador:
        mejor = -math.inf
        for i in range(9):
            if tablero[i] == "":
                tablero[i] = "O"
                mejor = max(mejor, minimax(tablero, False))
                tablero[i] = ""
        return mejor
    else:
        mejor = math.inf
        for i in range(9):
            if tablero[i] == "":
                tablero[i] = "X"
                mejor = min(mejor, minimax(tablero, True))
                tablero[i] = ""
        return mejor

def mejor_movimiento(tablero):
    mejor_val = -math.inf
    mov = -1
    for i in range(9):
        if tablero[i] == "":
            tablero[i] = "O"
            val = minimax(tablero, False)
            tablero[i] = ""
            if val > mejor_val:
                mejor_val = val
                mov = i
    return mov

# Demo: tablero con una situación parcial
tablero = ["X", "O", "X",
           "",  "O", "",
           "X", "",  ""]

print("Tablero actual:")
imprimir_tablero(tablero)

mov = mejor_movimiento(tablero)
tablero[mov] = "O"
print(f"La IA juega en posición {mov}:")
imprimir_tablero(tablero)

if hay_ganador(tablero, "O"):
    print("¡La IA ganó!")
elif all(c != "" for c in tablero):
    print("Empate.")
