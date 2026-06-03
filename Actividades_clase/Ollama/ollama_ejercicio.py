# Ejercicio: ¿Qué es Ollama? — Uso básico de la API local
# Ollama permite correr modelos de lenguaje (LLMs) localmente.
# Requiere tener Ollama instalado: https://ollama.com
# y un modelo descargado, ej: ollama pull llama3.2

import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO = "llama3.2"  # Cambia por el modelo que tengas instalado

def preguntar(prompt, modelo=MODELO):
    payload = {
        "model": modelo,
        "prompt": prompt,
        "stream": False,
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "Sin respuesta")
    except requests.exceptions.ConnectionError:
        return "Error: Ollama no está corriendo. Ejecuta 'ollama serve' primero."
    except Exception as e:
        return f"Error: {e}"

# Preguntas de prueba
preguntas = [
    "¿Qué es la inteligencia artificial en una oración?",
    "¿Cuál es la diferencia entre Machine Learning y Deep Learning?",
    "Dame un ejemplo simple de red neuronal.",
]

print(f"=== Consultas a Ollama ({MODELO}) ===\n")
for pregunta in preguntas:
    print(f"Pregunta: {pregunta}")
    respuesta = preguntar(pregunta)
    print(f"Respuesta: {respuesta}\n{'-'*50}\n")
