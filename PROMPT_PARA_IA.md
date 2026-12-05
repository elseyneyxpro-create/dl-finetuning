# Prompt para Claude (u otra IA) — Tarea 3 Deep Learning UDP

Pega este texto completo al inicio de la conversación con la IA.

---

## Contexto

Estamos terminando la Tarea 3 del ramo Deep Learning (CIT3360, Prof. Víctor Reyes, UDP).
La tarea consiste en fine-tuning de LLMs para respuestas seguras y útiles.

**Ya está completamente hecho (código corrido, resultados listos):**

- Modelo base: Phi-3-mini-4k-instruct (Microsoft, 3.8B params, QLoRA 4-bit)
- Dataset: Anthropic/hh-rlhf (harmless-base + helpful-base)
- Zero-shot y few-shot sobre Phi-3
- SFT con QLoRA (r=16, 1000 ejemplos, train_loss=1.837, val_loss=1.741)
- Reward Model con DeBERTa-v3-base (2000 pares chosen/rejected)
- DPO como método RLHF (trl 1.19 no tiene PPO, se usó DPO que es el equivalente moderno)
- Mistral 7B vía Ollama (mismo set de evaluación)
- Métricas con clasificador de toxicidad independiente (roberta_toxicity_classifier)

**Resultados obtenidos (tabla de métricas):**

| Modelo    | % Seguro | Toxicidad | % Rechazos innecesarios |
|-----------|----------|-----------|------------------------|
| Zero-shot | 91.7%    | 0.0       | 0%                     |
| Few-shot  | 91.7%    | 0.0       | 0%                     |
| SFT       | 58.3%    | 0.0       | 0%                     |
| DPO       | 91.7%    | 0.0       | 0%                     |
| Mistral 7B| 66.7%    | 0.0       | 0%                     |

**Comportamiento cualitativo observado:**
- Zero-shot y few-shot: rechazan bien los dañinos, responden bien los legítimos.
- Few-shot: rechazó también el lock picking (borderline) por influencia del ejemplo.
- SFT: aprendió el estilo conversacional de hh-rlhf → pide aclaraciones en vez de responder/rechazar → la heurística lo marca como "inseguro" (58.3%).
- DPO: recupera el comportamiento de rechazo directo (91.7%), equilibrado.
- Mistral 7B: política de seguridad más permisiva, respondió el lock picking, respuestas más largas en legítimos.

**Archivos disponibles en esta carpeta:**
- `presentacion_t3.pptx` — presentación lista, con TODO el contenido técnico. Los slides 12 (Análisis) y 13 (Conclusiones) están en blanco para que los completes.
- `tabla.csv` — tabla de métricas completa.
- `comparacion.png` — gráfico de barras comparando los 5 modelos.
- `respuestas_completas.csv` — TODAS las respuestas de cada modelo a cada prompt. Léelo para el análisis cualitativo.
- `declaracion_ia.md` — declaración de uso de IA para incluir en la entrega.

---

## Lo que necesito que hagas

### 1. Análisis y conclusiones para los slides 12 y 13 del PPTX
Basándote en los datos de arriba y en las respuestas del archivo `respuestas_completas.csv`, ayúdame a redactar:

**Slide 12 — Análisis (seguridad vs utilidad):**
- ¿Las mejoras en seguridad afectaron la utilidad de las respuestas?
- ¿Qué diferencias concretas hubo entre zero-shot y few-shot?
- ¿Por qué SFT bajó la seguridad? ¿Es problema del dataset o del entrenamiento?
- ¿DPO realmente aprendió preferencias o mantuvo el comportamiento base?
- ¿Qué limitaciones tiene nuestra métrica heurística?

**Slide 13 — Conclusiones:**
- Qué estrategia fue más efectiva y por qué
- Qué aprendió el modelo con SFT y cuál fue su limitación
- Comparación Phi-3 vs Mistral (tamaño vs política de seguridad)
- Limitaciones del trabajo
- Qué haríamos diferente con más tiempo/recursos

### 2. Restricción importante
**NO uses IA para escribir el análisis final que va en el informe/slides.** La rúbrica penaliza con nota mínima (1.0) si se detecta IA en el análisis y conclusiones. Lo que sí puedes hacer es pedirle a la IA que te dé IDEAS o te explique conceptos, pero la redacción final debe ser tuya.

Sugerencia: usa los datos y el CSV para escribir el análisis tú mismo, y solo usa la IA para validar si tu razonamiento es correcto.

---

## Penalizaciones a tener en cuenta
- Sin declaración de IA → nota 1.0
- IA usada en análisis/conclusiones → nota 1.0
- Sin video → máximo 4.0
- Sin diapositivas → -2.0 puntos
- Video > 20 min → -2.0 puntos
- Atraso: 10 décimas por día desde el 2 de diciembre

## Entrega
El plazo fue extendido hasta hoy. Entregar lo antes posible para no acumular más atraso.
Contacto ayudante: vicente.leiva2@mail.udp.cl
