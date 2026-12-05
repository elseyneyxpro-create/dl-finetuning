Set-Location $PSScriptRoot
$ErrorActionPreference = "Continue"
& {
    Write-Host "##### 1/4 setup" 
    .\setup.ps1
    Write-Host "##### 2/4 prueba Phi-3"
    .\venv\Scripts\python.exe 01_prueba_phi3.py
    Write-Host "##### 3/4 preparar datos"
    .\venv\Scripts\python.exe 03_preparar_datos.py --n 10000 --val 300
    Write-Host "##### 4/4 prueba corta SFT"
    .\venv\Scripts\python.exe 04_sft_qlora.py --n 5000 --max_steps 30
    Write-Host "##### TERMINADO"
} *>&1 | Tee-Object -FilePath log_paso1.txt
Read-Host "Listo. Enter para cerrar"
