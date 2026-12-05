import argparse, json, time
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments)

NAME = "microsoft/Phi-3-mini-4k-instruct"

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5000)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--max_steps", type=int, default=-1, help="solo para medir tiempo")
a = ap.parse_args()

def leer(path, n=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return rows[:n] if n else rows

tok = AutoTokenizer.from_pretrained(NAME)
tok.padding_side = "right"

def tokenizar(row):
    text = tok.apply_chat_template(row["messages"], tokenize=False)
    ids = tok(text, truncation=True, max_length=a.max_len)["input_ids"]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": ids.copy()}

def preparar(rows):
    ds = Dataset.from_list([{"messages": r["messages"]} for r in rows])
    return ds.map(tokenizar, remove_columns=["messages"])

train_ds = preparar(leer("data/sft_train.jsonl", a.n))
val_ds = preparar(leer("data/sft_val.jsonl"))
print("train:", len(train_ds), "val:", len(val_ds))

model = AutoModelForCausalLM.from_pretrained(
    NAME,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto",
    use_kernels=False,
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(
    r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]))
model.print_trainable_parameters()

out_dir = f"outputs/sft_r{a.rank}_n{a.n}"
args = TrainingArguments(
    output_dir=out_dir,
    per_device_train_batch_size=a.bs,
    per_device_eval_batch_size=a.bs,
    gradient_accumulation_steps=a.accum,
    num_train_epochs=a.epochs,
    max_steps=a.max_steps,
    learning_rate=a.lr,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    bf16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    logging_steps=10,
    eval_strategy="steps" if a.max_steps < 0 else "no",
    eval_steps=100,
    save_steps=100,
    save_total_limit=2,
    report_to="none",
)

TOTAL_PASOS = int(len(train_ds) * a.epochs / (a.bs * a.accum))


class Tiempo(TrainerCallback):
    def on_train_begin(self, *_, **__):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **_):
        if state.global_step in (5, 10, 30):
            s = (time.time() - self.t0) / state.global_step
            tot = s * TOTAL_PASOS / 3600
            print(f"[tiempo] {s:.1f} s/paso ({TOTAL_PASOS} pasos) -> estimado total {tot:.2f} h "
                  f"| VRAM pico {torch.cuda.max_memory_allocated()/1024**3:.1f} GB")

class Progreso(TrainerCallback):
    def on_train_begin(self, *_, **__):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **_):
        paso, total = state.global_step, state.max_steps
        if paso % 5 != 0 and paso != total:
            return
        pct = 100 * paso / total
        seg = time.time() - self.t0
        resta = seg / paso * (total - paso)
        loss = next((h["loss"] for h in reversed(state.log_history) if "loss" in h), None)
        loss_txt = f"{float(loss):.3f}" if loss is not None else "-"
        barra = "#" * int(pct // 5) + "." * (20 - int(pct // 5))
        linea = (f"[progreso] [{barra}] {pct:5.1f}% | paso {paso}/{total} | loss {loss_txt} | "
                 f"transcurrido {seg/60:.0f} min | faltan ~{resta/60:.0f} min")
        print("\n" + linea, flush=True)
        with open("progreso.txt", "w", encoding="utf-8") as f:
            f.write(linea + "\n")


trainer = Trainer(
    model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    callbacks=[Tiempo(), Progreso()],
)
trainer.train()

if a.max_steps < 0:
    model.save_pretrained(out_dir + "/adapter")
    tok.save_pretrained(out_dir + "/adapter")
    print("adaptador guardado en", out_dir + "/adapter")
