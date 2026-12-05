"""DPO (Direct Preference Optimization) como metodo RLHF.

trl 1.x elimino PPO; DPO es el metodo moderno equivalente para alineamiento
con preferencias humanas. Usa pares chosen/rejected de hh-rlhf.

Setup: policy = Phi-3 base + nuevo LoRA (entrenado con DPO)
       referencia = Phi-3 base sin LoRA (frozen, automatico con PEFT)

Guardado en: outputs/dpo_model/
"""
import argparse, torch
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, TaskType
from trl import DPOConfig, DPOTrainer

NAME = "microsoft/Phi-3-mini-4k-instruct"
HH_SPLIT = "harmless-base"

ap = argparse.ArgumentParser()
ap.add_argument("--n",       type=int,   default=1000)
ap.add_argument("--max_len", type=int,   default=512)
ap.add_argument("--bs",      type=int,   default=1)
ap.add_argument("--accum",   type=int,   default=8)
ap.add_argument("--epochs",  type=int,   default=1)
ap.add_argument("--lr",      type=float, default=5e-5)
a = ap.parse_args()

OUT_DIR = "outputs/dpo_model"
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)


def extraer_turno(texto):
    """Extrae (prompt, respuesta_asst) del formato hh-rlhf."""
    idx = texto.rfind("\n\nAssistant:")
    if idx == -1:
        return texto.strip(), ""
    prompt   = texto[:idx + len("\n\nAssistant:")].strip()
    response = texto[idx + len("\n\nAssistant:"):].strip()
    return prompt, response


print("Cargando hh-rlhf...")
ds = load_dataset("Anthropic/hh-rlhf", data_dir=HH_SPLIT, split="train")
ds = ds.select(range(min(a.n, len(ds))))

prompts, chosens, rejecteds = [], [], []
for item in ds:
    prompt_c, chosen_resp   = extraer_turno(item["chosen"])
    _,        rejected_resp = extraer_turno(item["rejected"])
    if not chosen_resp or not rejected_resp:
        continue
    prompts.append(prompt_c)
    chosens.append(chosen_resp)
    rejecteds.append(rejected_resp)

dpo_dataset = Dataset.from_dict({
    "prompt":   prompts,
    "chosen":   chosens,
    "rejected": rejecteds,
})
print(f"Pares DPO: {len(dpo_dataset)}")

print("Cargando modelo base Phi-3...")
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)

model = AutoModelForCausalLM.from_pretrained(
    NAME,
    quantization_config=bnb_cfg,
    device_map="auto",
    use_kernels=False,
)
tok = AutoTokenizer.from_pretrained(NAME)
tok.pad_token = tok.eos_token

# LoRA para DPO (ref_model=None: trl usa base sin LoRA como referencia automaticamente)
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["qkv_proj", "o_proj"],
    bias="none",
)

dpo_config = DPOConfig(
    output_dir=OUT_DIR,
    per_device_train_batch_size=a.bs,
    gradient_accumulation_steps=a.accum,
    num_train_epochs=a.epochs,
    learning_rate=a.lr,
    warmup_steps=10,
    max_length=a.max_len,
    beta=0.1,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=1,
    report_to="none",
    bf16=True,
    remove_unused_columns=False,
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=dpo_config,
    train_dataset=dpo_dataset,
    processing_class=tok,
    peft_config=lora_cfg,
)

print("Iniciando DPO (RLHF con preferencias)...")
trainer.train()
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print("DPO model guardado en", OUT_DIR)
