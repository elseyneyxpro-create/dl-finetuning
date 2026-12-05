# Declaracion de uso de herramientas generativas de IA

## Herramienta utilizada
Claude (Anthropic) — versión claude-sonnet-4-6.

## Usos declarados

### Codigo y scripts (Claude escribio o depuro)
- Verificacion del entorno y GPU (`00_check_gpu.py`, `01_prueba_phi3.py`, `setup.ps1`)
- Visualizacion del dataset (`02_ver_dataset.py`)
- Preparacion de datos SFT (`03_preparar_datos.py`)
- Fine-tuning SFT con QLoRA (`04_sft_qlora.py`)
- Scripts de inferencia zero-shot, few-shot, SFT y DPO (`05` al `10`)
- Entrenamiento del reward model con DeBERTa-v3 (`08_reward_model.py`)
- Entrenamiento DPO como metodo RLHF (`09_ppo.py`, reescrito desde PPO a DPO por
  incompatibilidad de trl 1.19 que elimino PPOTrainer)
- Calculo de metricas y generacion de graficos (`11_metricas.py`)
- Evaluacion de Mistral 7B via Ollama (`12_eval_mistral.py`)
- Scripts de orquestacion (`correr_sft.ps1`, `correr_todo.ps1`)
- Contenido de los prompts de evaluacion (`data/eval_prompts.jsonl`)
- Ejemplos few-shot (`data/few_shot_examples.json`)
- Depuracion de errores de compatibilidad (transformers 5.x, trl 1.19, bitsandbytes)

### Explicacion de conceptos
- Zero-shot, few-shot, SFT, RLHF, DPO, QLoRA, reward model.

## Lo que NO se uso IA para hacer
- Diseno de la metodologia de evaluacion.
- Analisis de resultados y conclusiones.
- Redaccion del informe o diapositivas.
- Interpretacion cualitativa de las respuestas de los modelos.

## Fecha
2026-12-05
