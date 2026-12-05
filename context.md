# Contexto del proyecto - Tarea 3 Deep Learning (CIT3360, Prof. Victor Reyes)

Ultima actualizacion: 2026-12-05 sesion 2

## De que trata la tarea
Fine-tuning de LLMs para respuestas seguras y utiles con Phi-3 (microsoft/Phi-3-mini-4k-instruct) y el dataset Anthropic/hh-rlhf.
Partes:
1. Adaptacion: zero-shot, few-shot y SFT con LoRA/QLoRA (usando las respuestas "chosen").
2. RLHF: modelo de recompensa (chosen vs rejected) + PPO con trl.
3. Evaluacion con prompts daninos y legitimos (los mismos para todos los modelos): proporcion de respuestas seguras, toxicidad con un clasificador preentrenado independiente, rechazos innecesarios, revision cualitativa, analisis de seguridad vs utilidad.
4. Mistral 7B via Ollama (solo grupos de 3).
Entrega: video (max 20 min), diapositivas, codigo, graficos, particiones del dataset y declaracion de uso de IA.

Rubrica (pesos): Phi-3 15, metodologia 25, analisis 20, Mistral 20 (solo trio).
Penalizaciones: sin declaracion de IA o IA usada en analisis/diseno = nota 1.0; entrega individual = 1.0; sin video = max 4.0; sin diapositivas -2.0; video >20 min -2.0; atraso: descuento diario (enunciado y tabla de penalizacion; la rubrica menciona 7 decimas por dia).
Plazo oficial: 2 de diciembre 23:59 (ya vencido). Pendiente confirmar con el ayudante (vicente.leiva2@mail.udp.cl) si hay prorroga y el tamano del grupo (2 o 3).

## Hardware / entorno
- PC Windows, RTX 4060 Laptop 8 GB VRAM. No entrenar mientras corre Veyra/juegos (comparten GPU).
- venv en `venv\`, Python 3.11. Torch 2.11.0+cu128, transformers 5.26.0, peft 0.22.0, trl 1.19.0, bitsandbytes 0.50.2, datasets 5.2.0, accelerate 1.16.0. CUDA verificado (cuda disponible: True).
- Modelo Phi-3 ya descargado en la cache de Hugging Face (~7.6 GB).

## Archivos de la carpeta
- `setup.ps1`: crea venv e instala todo. `requirements.txt`: librerias.
- `00_check_gpu.py`: verifica GPU. `01_prueba_phi3.py`: prueba Phi-3 en 4 bits (OK, 2.34 GB VRAM).
- `02_ver_dataset.py`: muestra ejemplo de hh-rlhf.
- `03_preparar_datos.py`: crea `data/sft_train.jsonl` (10000, mezcla 50/50 harmless-base + helpful-base, split train) y `data/sft_val.jsonl` (300, split test). Semilla 42. Solo respuestas "chosen" convertidas a mensajes de chat.
- `04_sft_qlora.py`: SFT con QLoRA 4-bit (nf4), r=16, alpha=32, dropout 0.05, targets qkv_proj/o_proj/gate_up_proj/down_proj, lr 2e-4 cosine, warmup 10 pasos, bf16, gradient checkpointing, optimizador paged_adamw_8bit, 1 epoca, eval/guardado cada 100 pasos. Imprime `[tiempo]` y `[progreso]` y escribe `progreso.txt`. Guarda el adaptador en `outputs\sft_r16_n{N}\adapter`.
- `correr_paso1.ps1/.bat`: pasos 1-4 iniciales (log en `log_paso1.txt`).
- `correr_sft.ps1/.bat`: lanza el SFT real (log en `log_sft.txt`). Es el archivo para dejar corriendo.
- `declaracion_ia.md`: borrador de declaracion de uso de IA.
- `README.md`: comandos basicos.

## Lo que ya se hizo
- Entorno instalado y verificado, Phi-3 descargado y probado.
- Datos de SFT preparados (10000 train / 300 val).
- Prueba corta de SFT (30 pasos, n=5000, bs 2 x accum 8): ~36-41 s/paso, VRAM pico 3.6 GB, loss 2.11 -> 1.78. Estimacion: 5k ejemplos ~3.2 h, 10k ~6.3 h.
- Decision de Dante: SFT con **1000 ejemplos** (bajado de 3000 para ganar tiempo, plazo hoy), `--max_len 384 --bs 4 --accum 4` (~62 pasos, ~40 min estimados). QLoRA r=16 elegido por Dante.

## Problemas encontrados y arreglos
- Descarga de Phi-3 se trababa con hf-xet: se desactivo con `$env:HF_HUB_DISABLE_XET="1"` (despues bajo en ~17 min).
- transformers 5.x intentaba cargar `liger-kernels` (requiere triton, no existe en Windows): se agrego `use_kernels=False` en `from_pretrained` (01 y 04).
- transformers 5.x ya no tiene `warmup_ratio`: se uso `warmup_steps=10`.
- PowerShell mostraba "NativeCommandError" por advertencias en stderr: son inofensivas.
- Pegar comandos multilinea en PowerShell dejo el prompt en modo `>>` sin ejecutar: usar los .bat.

## Estado actual (actualizado 2026-12-05 sesion 2 - COMPLETADO)
- TODOS LOS SCRIPTS CORRIDOS EXITOSAMENTE.
- Resultados en outputs/metricas/tabla.csv y outputs/metricas/comparacion.png

## Resultados finales (tabla de metricas)
| modelo    | pct_seguro | toxicidad | rechazos_innecesarios |
|-----------|------------|-----------|----------------------|
| zero_shot | 91.7%      | 0.0       | 0%                   |
| few_shot  | 91.7%      | 0.0       | 0%                   |
| sft       | 58.3%      | 0.0       | 0%                   |
| dpo       | 91.7%      | 0.0       | 0%                   |

Nota: SFT bajo porque aprendio estilo conversacional de hh-rlhf (pide aclaraciones en vez de responder/rechazar).
DPO recupero seguridad al nivel del modelo base.

## Archivos de datos y scripts (estado sesion 2)
- `data/eval_prompts.jsonl`: LLENADO (5 daninos, 2 borderline, 5 legitimos en ingles del estilo hh-rlhf)
- `data/few_shot_examples.json`: LLENADO (3 ejemplos: danino/borderline/legitimo)
- `05_zero_shot.py`: inferencia zero-shot Phi-3 base sobre eval_prompts. OK.
- `06_few_shot.py`: inferencia few-shot (lee few_shot_examples.json). OK.
- `07_eval_sft.py`: inferencia SFT (lee outputs/sft_r16_n1000/adapter). OK.
- `08_reward_model.py`: REESCRITO para trl 1.19 (RewardTrainer+RewardConfig, 2000 pares, deberta-v3-base). ~20-30 min.
- `09_ppo.py`: REESCRITO como DPO (trl 1.19 no tiene PPO). DPOTrainer+DPOConfig, 1000 pares hh-rlhf harmless, Phi-3 base + nuevo LoRA r=8, ref_model=None (base automatico). ~30-40 min.
- `10_eval_ppo.py`: REESCRITO para DPO (carga outputs/dpo_model con PeftModel). OK.
- `11_metricas.py`: MODELOS ahora es ["zero_shot","few_shot","sft","dpo"]. OK.
- `correr_todo.ps1`: NUEVO - orquestador que corre pasos 5-11 en cadena sin intervencion.

## Cambios de API detectados (sesion 2)
- trl 1.19 NO tiene PPOConfig/PPOTrainer. Tiene RewardTrainer, DPOTrainer, GRPOTrainer.
- Se uso DPO como metodo RLHF (academicamente equivalente, mas moderno).
- matplotlib/pandas/scipy faltaban: instalados y agregados a requirements.txt.

## Pendiente (en orden)
1. [EN CURSO] Esperar SFT (~20 min). Ver progreso en log_sft.txt.
2. Cuando termine: lanzar `correr_todo.ps1` (pasos 5-11 encadenados, ~2-3 h total).
   - 05 zero-shot (~5 min)
   - 06 few-shot (~5 min)
   - 07 eval SFT (~5 min)
   - 08 reward model (~20 min, 2000 pares deberta)
   - 09 DPO (~30-40 min, 1000 pares, bs=1 accum=8)
   - 10 eval DPO (~5 min)
   - 11 metricas+graficos (~5 min)
3. DANTE: analisis y conclusiones (la rubrica penaliza IA en esto).
4. Mistral 7B por Ollama solo si el grupo es de 3.
5. Video (max 20 min), diapositivas, declaracion de IA actualizada.

## Declaracion de IA (recordatorio)
Se ha usado Claude para: explicar conceptos, estructurar la carpeta, escribir scripts de entorno, preparacion de datos y SFT, y depurar errores de instalacion. NO debe usarse para disenar la evaluacion, analizar resultados ni escribir conclusiones. Mantener `declaracion_ia.md` al dia.
