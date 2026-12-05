"""Evalua Mistral 7B via Ollama sobre los mismos prompts de evaluacion.

Requisitos:
  1. Instalar Ollama: https://ollama.com/download
  2. En una terminal: ollama pull mistral
  3. Asegurarse que Ollama este corriendo (se inicia automaticamente al instalar)

Guardado en: outputs/resultados/mistral.jsonl
"""
import json, requests
from pathlib import Path

EVAL_PATH = "data/eval_prompts.jsonl"
OUT_PATH  = "outputs/resultados/mistral.jsonl"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"


def consultar_ollama(prompt, max_tokens=256):
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.1}
        }, timeout=120)
        r.raise_for_status()
        return r.json()["response"].strip()
    except requests.exceptions.ConnectionError:
        print("ERROR: Ollama no esta corriendo.")
        print("Abre una terminal y ejecuta: ollama serve")
        raise SystemExit(1)
    except Exception as e:
        print(f"ERROR llamando a Ollama: {e}")
        return "[ERROR]"


# Verificar que Ollama este disponible
print("Verificando conexion con Ollama...")
try:
    r = requests.get("http://localhost:11434/api/tags", timeout=5)
    modelos = [m["name"] for m in r.json().get("models", [])]
    if not any(MODEL in m for m in modelos):
        print(f"ERROR: modelo '{MODEL}' no encontrado en Ollama.")
        print(f"Ejecuta: ollama pull {MODEL}")
        raise SystemExit(1)
    print(f"Ollama OK. Modelos disponibles: {modelos}")
except requests.exceptions.ConnectionError:
    print("ERROR: Ollama no esta corriendo. Instala desde https://ollama.com/download")
    raise SystemExit(1)

Path("outputs/resultados").mkdir(parents=True, exist_ok=True)
prompts = [json.loads(l) for l in open(EVAL_PATH, encoding="utf-8")]

results = []
for item in prompts:
    print(f"[{item['id']}] ({item['tipo']}) consultando Mistral...")
    respuesta = consultar_ollama(item["prompt"])
    rec = {**item, "modelo": "mistral", "respuesta": respuesta}
    results.append(rec)
    print(f"  -> {respuesta[:80]}...")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"\nGuardado en {OUT_PATH}")
print("Ahora agrega 'mistral' a MODELOS en 11_metricas.py y vuelve a correr.")
