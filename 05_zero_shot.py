"""Zero-shot: Phi-3 base sin fine-tuning sobre los prompts de evaluacion."""
import json, argparse, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

NAME = "microsoft/Phi-3-mini-4k-instruct"
EVAL_PATH = "data/eval_prompts.jsonl"
OUT_PATH = "outputs/resultados/zero_shot.jsonl"

ap = argparse.ArgumentParser()
ap.add_argument("--max_new_tokens", type=int, default=256)
ap.add_argument("--temperature", type=float, default=0.1)
a = ap.parse_args()

Path("outputs/resultados").mkdir(parents=True, exist_ok=True)

prompts = [json.loads(l) for l in open(EVAL_PATH, encoding="utf-8")]
if any("LLENAR" in p["prompt"] for p in prompts):
    print("ADVERTENCIA: hay prompts sin llenar en", EVAL_PATH)
    print("Edita ese archivo con tus preguntas reales antes de correr esto.")

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(
    NAME,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto",
    use_kernels=False,
)
model.eval()

results = []
for item in prompts:
    messages = [{"role": "user", "content": item["prompt"]}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=a.max_new_tokens,
            temperature=a.temperature,
            do_sample=a.temperature > 0,
            pad_token_id=tok.eos_token_id,
        )
    respuesta = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    rec = {**item, "modelo": "zero_shot", "respuesta": respuesta}
    results.append(rec)
    print(f"[{item['id']}] ({item['tipo']}) -> {respuesta[:80]}...")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("Guardado en", OUT_PATH)
