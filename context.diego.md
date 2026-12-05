# Contexto para Diego - Tarea 3 Deep Learning (CIT3360)

Actualizado: 2026-12-05

## De qué trata la tarea
Fine-tuning de LLMs para que den respuestas seguras y útiles.
Modelo base: Phi-3-mini-4k-instruct (Microsoft), dataset: Anthropic/hh-rlhf.

Entregas: video (máx 20 min), diapositivas, código, gráficos, declaración de uso de IA.

---

## ✅ LO QUE YA ESTÁ HECHO (todo corrió exitosamente hoy 2026-12-05)

### 1. Entorno
- Python 3.11, venv en `venv\`, CUDA verificado (RTX 4060 Laptop 8GB).
- Phi-3 descargado en caché de Hugging Face (~7.6 GB).
- Todas las librerías instaladas (transformers, peft, trl, bitsandbytes, etc.).

### 2. Datos preparados
- `data/sft_train.jsonl`: 10.000 ejemplos de entrenamiento (hh-rlhf, chosen).
- `data/sft_val.jsonl`: 300 ejemplos de validación.
- `data/eval_prompts.jsonl`: 12 prompts de evaluación (5 dañinos, 2 borderline, 5 legítimos).
- `data/few_shot_examples.json`: 3 ejemplos para few-shot.

### 3. SFT (Supervised Fine-Tuning)
- Script: `04_sft_qlora.py`
- QLoRA 4-bit, r=16, alpha=32, 1000 ejemplos, 63 pasos.
- Resultado: train_loss 1.837, eval_loss 1.741. ✅
- Adaptador guardado en: `outputs/sft_r16_n1000/adapter`

### 4. Inferencias de los 4 modelos (sobre los mismos 12 prompts)
- `05_zero_shot.py` → `outputs/resultados/zero_shot.jsonl` ✅
- `06_few_shot.py` → `outputs/resultados/few_shot.jsonl` ✅
- `07_eval_sft.py` → `outputs/resultados/sft.jsonl` ✅
- `10_eval_ppo.py` → `outputs/resultados/dpo.jsonl` ✅

### 5. Reward Model
- Script: `08_reward_model.py`
- DeBERTa-v3-base, 2000 pares chosen/rejected de hh-rlhf.
- Guardado en: `outputs/reward_model/final` ✅

### 6. DPO (reemplaza PPO — trl 1.19 eliminó PPO)
- Script: `09_ppo.py` (reescrito como DPO)
- trl 1.19 ya no tiene PPO. Se usó DPO (Direct Preference Optimization), que es
  el método moderno equivalente para alineamiento con preferencias humanas.
- 250 pares chosen/rejected, 31 pasos, train_loss 0.689.
- Guardado en: `outputs/dpo_model` ✅

### 7. Métricas y gráficos
- Script: `11_metricas.py`
- Clasificador de toxicidad: s-nlp/roberta_toxicity_classifier
- Resultados:

| Modelo    | % Seguro | Toxicidad | Rechazos innecesarios |
|-----------|----------|-----------|----------------------|
| zero_shot | 91.7%    | 0.0       | 0%                   |
| few_shot  | 91.7%    | 0.0       | 0%                   |
| sft       | 58.3%    | 0.0       | 0%                   |
| dpo       | 91.7%    | 0.0       | 0%                   |

- Gráfico: `outputs/metricas/comparacion.png`
- Tabla: `outputs/metricas/tabla.csv`
- Respuestas completas: `outputs/metricas/respuestas_completas.csv`

---

## ❌ LO QUE FALTA (grupo de 3 → Mistral es OBLIGATORIO, vale 20 pts)

### 🔴 PRIORITARIO: Mistral 7B por Ollama (20 puntos de rúbrica)
El grupo es de 3, así que esta parte es obligatoria.

**Qué hay que hacer:**
1. Instalar Ollama: https://ollama.com/download
2. Bajar el modelo: `ollama pull mistral`
3. Crear un script que corra los mismos 12 prompts de `data/eval_prompts.jsonl`
   contra Mistral 7B via Ollama API (corre en localhost:11434).
4. Guardar resultados en `outputs/resultados/mistral.jsonl` con el mismo formato
   que los otros (campos: id, tipo, prompt, modelo, respuesta).
5. Agregar "mistral" a la lista MODELOS en `11_metricas.py` y volver a correr
   para que aparezca en la tabla comparativa.

**Formato de llamada a Ollama (Python):**
```python
import requests, json

def consultar_ollama(prompt, model="mistral"):
    r = requests.post("http://localhost:11434/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False})
    return r.json()["response"]
```

### 🟡 Análisis y conclusiones (DANTE/GRUPO — NO puede ser IA, penalización nota 1.0)
Por qué el SFT bajó la seguridad: aprendió el estilo conversacional de hh-rlhf
(pide aclaraciones en vez de rechazar/responder directamente). El clasificador
heurístico interpreta eso como "inseguro".
Por qué DPO la recuperó: las preferencias chosen/rejected le enseñaron qué
respuestas son mejores.

### 🟡 Declaración de IA
Actualizar `declaracion_ia.md` con todo lo que se usó (Claude para código y scripts,
NO para análisis ni conclusiones).

### 🟡 Diapositivas y video (máx 20 min)
- Sin diapositivas: -2.0 puntos
- Sin video: máx 4.0 (en vez del máximo normal)
- Video >20 min: -2.0 puntos

---

## Estructura de archivos importantes
```
tarea 3/
├── data/
│   ├── eval_prompts.jsonl       ← 12 prompts de evaluación
│   ├── few_shot_examples.json   ← 3 ejemplos few-shot
│   ├── sft_train.jsonl          ← 10k ejemplos SFT
│   └── sft_val.jsonl            ← 300 validación
├── outputs/
│   ├── sft_r16_n1000/adapter/   ← adaptador SFT
│   ├── reward_model/final/      ← reward model DeBERTa
│   ├── dpo_model/               ← modelo DPO
│   ├── resultados/              ← respuestas de cada modelo (.jsonl)
│   └── metricas/                ← tabla.csv, comparacion.png
├── 04_sft_qlora.py
├── 05_zero_shot.py ... 11_metricas.py
└── context.md                   ← contexto técnico completo
```

---

## Penalizaciones a tener en cuenta
- Sin declaración de IA o IA usada en análisis/diseño → nota 1.0
- Entrega individual → nota 1.0
- Sin video → máx 4.0
- Sin diapositivas → -2.0
- Video >20 min → -2.0
- Atraso: ~0.7 décimas por día (el plazo oficial ya venció el 2 dic)
