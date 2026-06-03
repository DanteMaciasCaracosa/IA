# Ejercicio: Espacio de Estados
# Representamos el problema del semáforo como un espacio de estados.
# Estados: Rojo, Amarillo, Verde
# Transiciones: cada estado lleva al siguiente según las reglas del semáforo.

estado_inicial = "Rojo"

transiciones = {
    "Rojo":     "Verde",
    "Verde":    "Amarillo",
    "Amarillo": "Rojo",
}

def simular_semaforo(estado, pasos):
    print(f"Estado inicial: {estado}")
    for i in range(pasos):
        estado = transiciones[estado]
        print(f"  Paso {i+1}: {estado}")

simular_semaforo(estado_inicial, pasos=6)

# -------------------------------------------------------
# Ejercicio extra: espacio de estados del problema del cubo 2x1
# Un cubo puede estar en posición A o B sobre una mesa.
# Acción "mover" lo cambia de posición.

print("\n--- Cubo en mesa ---")
posicion = "A"
for _ in range(4):
    posicion = "B" if posicion == "A" else "A"
    print(f"Cubo en posición: {posicion}")
