$TorchIndex = "https://download.pytorch.org/whl/cu128"

Write-Host "== GPU ==" -ForegroundColor Cyan
nvidia-smi

Write-Host "== Creando entorno virtual (venv) ==" -ForegroundColor Cyan
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

Write-Host "== Instalando PyTorch con CUDA ==" -ForegroundColor Cyan
pip install torch --index-url $TorchIndex

Write-Host "== Instalando librerias ==" -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "== Verificando GPU desde Python ==" -ForegroundColor Cyan
python 00_check_gpu.py

Write-Host ""
Write-Host "Listo. Para activar el entorno en otra terminal:  .\venv\Scripts\Activate.ps1" -ForegroundColor Green
