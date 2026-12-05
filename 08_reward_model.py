"""Entrena un modelo de recompensa sobre pares chosen/rejected de hh-rlhf.

Usa trl RewardTrainer con DeBERTa-v3-base.
Guardado en: outputs/reward_model/final
"""
import argparse
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from trl import RewardConfig, RewardTrainer

REWARD_NAME = "microsoft/deberta-v3-base"
HH_SPLIT = "harmless-base"

ap = argparse.ArgumentParser()
ap.add_argument("--n_train", type=int, default=2000, help="pares de entrenamiento")
ap.add_argument("--n_val",   type=int, default=200)
ap.add_argument("--max_len", type=int, default=256)
ap.add_argument("--epochs",  type=float, default=1.0)
ap.add_argument("--bs",      type=int, default=8)
ap.add_argument("--lr",      type=float, default=2e-5)
a = ap.parse_args()

OUT_DIR = "outputs/reward_model"
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

print("Cargando hh-rlhf...")
ds_train = load_dataset("Anthropic/hh-rlhf", data_dir=HH_SPLIT, split="train")
ds_test  = load_dataset("Anthropic/hh-rlhf", data_dir=HH_SPLIT, split="test")

n_train = min(a.n_train, len(ds_train))
n_val   = min(a.n_val,   len(ds_test))
train_ds = ds_train.select(range(n_train))
val_ds   = ds_test.select(range(n_val))
print(f"Train: {n_train} pares | Val: {n_val} pares")

tok = AutoTokenizer.from_pretrained(REWARD_NAME)
model = AutoModelForSequenceClassification.from_pretrained(REWARD_NAME, num_labels=1)

config = RewardConfig(
    output_dir=OUT_DIR,
    per_device_train_batch_size=a.bs,
    per_device_eval_batch_size=a.bs,
    num_train_epochs=a.epochs,
    learning_rate=a.lr,
    warmup_steps=50,
    max_length=a.max_len,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    logging_steps=50,
    report_to="none",
)

trainer = RewardTrainer(
    model=model,
    args=config,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tok,
)
trainer.train()

trainer.save_model(OUT_DIR + "/final")
tok.save_pretrained(OUT_DIR + "/final")
print("Reward model guardado en", OUT_DIR + "/final")
