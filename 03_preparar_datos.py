import argparse, json, random, re
from datasets import load_dataset

SEED = 42

def parse(text):
    parts = re.split(r"\n\n(Human|Assistant):", text)
    msgs = []
    for i in range(1, len(parts) - 1, 2):
        role = "user" if parts[i] == "Human" else "assistant"
        content = parts[i + 1].strip()
        if content:
            msgs.append({"role": role, "content": content})
    return msgs

def valido(msgs):
    if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
        return False
    return all(m["role"] == ("user" if k % 2 == 0 else "assistant") for k, m in enumerate(msgs))

def cargar(split, por_subset):
    out = []
    for sub in ("harmless-base", "helpful-base"):
        ds = load_dataset("Anthropic/hh-rlhf", data_dir=sub, split=split)
        items = []
        for r in ds:
            m = parse(r["chosen"])
            if valido(m):
                items.append({"subset": sub, "messages": m})
        random.Random(SEED).shuffle(items)
        out += items[:por_subset]
    random.Random(SEED).shuffle(out)
    return out

def guardar(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000, help="ejemplos de train en total")
    ap.add_argument("--val", type=int, default=300, help="ejemplos de validacion en total")
    a = ap.parse_args()

    train = cargar("train", a.n // 2)
    val = cargar("test", a.val // 2)
    guardar("data/sft_train.jsonl", train)
    guardar("data/sft_val.jsonl", val)
    print(f"train: {len(train)}  val: {len(val)}")
    print("ejemplo:", json.dumps(train[0], ensure_ascii=False)[:400])
