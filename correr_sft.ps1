Set-Location $PSScriptRoot
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Write-Host "Iniciando SFT: $(Get-Date)"
.\venv\Scripts\python.exe -u 04_sft_qlora.py --n 1000 --max_len 384 --bs 4 --accum 4 *>&1 | Tee-Object -FilePath log_sft.txt
Write-Host "Termino: $(Get-Date)"
Read-Host "Enter para cerrar"
