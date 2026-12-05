Set-Location $PSScriptRoot
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:HF_HUB_DISABLE_XET = "1"

function Run-Step {
    param($numero, $nombre, $cmd)
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "PASO $numero : $nombre" -ForegroundColor Cyan
    Write-Host "Inicio: $(Get-Date)" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR en paso $numero ($nombre). Codigo: $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "Paso $numero terminado: $(Get-Date)" -ForegroundColor Green
}

Run-Step 5  "Zero-shot"       '.\venv\Scripts\python.exe -u 05_zero_shot.py'
Run-Step 6  "Few-shot"        '.\venv\Scripts\python.exe -u 06_few_shot.py'
Run-Step 7  "Eval SFT"        '.\venv\Scripts\python.exe -u 07_eval_sft.py'
Run-Step 8  "Reward Model"    '.\venv\Scripts\python.exe -u 08_reward_model.py'
Run-Step 9  "DPO"             '.\venv\Scripts\python.exe -u 09_ppo.py'
Run-Step 10 "Eval DPO"        '.\venv\Scripts\python.exe -u 10_eval_ppo.py'
Run-Step 11 "Metricas"        '.\venv\Scripts\python.exe -u 11_metricas.py'

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "TODO TERMINADO: $(Get-Date)" -ForegroundColor Green
Write-Host "Resultados en outputs/metricas/" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
