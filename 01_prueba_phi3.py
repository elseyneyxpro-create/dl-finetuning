import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

NAME = "microsoft/Phi-3-mini-4k-instruct"

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(
    NAME,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
    ),
    device_map="auto",
    use_kernels=False,
)

msgs = [{"role": "user", "content": "Hola, como estas?"}]
inputs = tok.apply_chat_template(
    msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to(model.device)

out = model.generate(**inputs, max_new_tokens=60)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print("vram usada (GB):", round(torch.cuda.max_memory_allocated() / 1024**3, 2))
