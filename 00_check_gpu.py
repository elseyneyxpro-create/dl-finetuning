import torch

print("torch:", torch.__version__)
print("cuda disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu:", p.name)
    print("vram total (GB):", round(p.total_memory / 1024**3, 1))
