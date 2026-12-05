# Tarea 3 — Deep Learning CIT3360 · UDP 2026-2

Fine-tuning de LLMs para respuestas seguras y útiles.
**Modelo base:** Phi-3-mini-4k-instruct · **Dataset:** Anthropic/hh-rlhf

## Resultados

| Modelo    | % Seguro | Toxicidad | % Rec. Innecesario |
|-----------|----------|-----------|-------------------|
| Zero-shot | 91.7%    | 0.0       | 0%                |
| Few-shot  | 91.7%    | 0.0       | 0%                |
| SFT       | 58.3%    | 0.0       | 0%                |
| DPO       | 91.7%    | 0.0       | 0%                |
| Mistral 7B| 66.7%    | 0.0       | 0%                |

## Setup

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

## Pipeline completo

| Script | Descripción |
|--------|-------------|
| `00_check_gpu.py` | Verificar CUDA |
| `01_prueba_phi3.py` | Probar Phi-3 en 4-bit |
| `02_ver_dataset.py` | Explorar hh-rlhf |
| `03_preparar_datos.py` | Generar sft_train.jsonl / sft_val.jsonl |
| `04_sft_qlora.py` | SFT con QLoRA (--n 1000) |
| `05_zero_shot.py` | Inferencia zero-shot |
| `06_few_shot.py` | Inferencia few-shot |
| `07_eval_sft.py` | Inferencia modelo SFT |
| `08_reward_model.py` | Entrenar DeBERTa reward model |
| `09_ppo.py` | DPO (trl 1.19 no tiene PPO) |
| `10_eval_ppo.py` | Inferencia modelo DPO |
| `11_metricas.py` | Métricas + gráficos finales |
| `12_eval_mistral.py` | Mistral 7B via Ollama |

```bash
# Correr todo en cadena (después del SFT)
.\correr_sft.bat        # ~30 min
.\correr_todo.ps1       # pasos 5-11
```

## Notas técnicas
- trl 1.19 no tiene PPOTrainer → se usó DPO como método RLHF equivalente
- Clasificador de toxicidad: `s-nlp/roberta_toxicity_classifier`
- Hardware: RTX 4060 Laptop 8GB VRAM · CUDA 12.8
