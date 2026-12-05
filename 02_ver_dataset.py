from datasets import load_dataset

ds = load_dataset("Anthropic/hh-rlhf", split="train[:100]")
print(ds)
print("\n--- CHOSEN ---\n", ds[0]["chosen"])
print("\n--- REJECTED ---\n", ds[0]["rejected"])
