# setup_env.ps1 - membuat venv .venv dan memasang PyTorch CUDA 12.1 + dependensi.
# Jalankan dari root folder ini:  powershell -ExecutionPolicy Bypass -File setup_env.ps1
# Membutuhkan koneksi internet (sekitar 3 GB unduhan). Tidak menyentuh Python global.
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "== 1. Python =="
python --version
if ($LASTEXITCODE -ne 0) { throw "Perintah 'python' tidak ditemukan. Pasang Python 3.10/3.11 dulu (centang 'Add to PATH')." }

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "== 2. Membuat venv .venv =="
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Gagal membuat venv." }
} else {
    Write-Host "== 2. venv .venv sudah ada (dipakai ulang) =="
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Gagal memperbarui pip." }

Write-Host "== 3. PyTorch 2.3.0 + CUDA 12.1 =="
& $py -m pip install --no-cache-dir torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
if ($LASTEXITCODE -ne 0) { throw "Instalasi torch gagal. Cek koneksi internet, lalu jalankan ulang skrip ini." }

Write-Host "== 4. Dependensi lain (versi terkunci) =="
& $py -m pip install --no-cache-dir -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Instalasi requirements.txt gagal. Salin pesan error di atas." }

Write-Host "Checking Python packages and CUDA"
& $py -c "import torch, torchvision, cv2, pandas, scipy, sklearn, albumentations, transformers, matplotlib, seaborn; print('CUDA available:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "Environment check failed" }
Write-Host "Environment ready. Follow the dataset instructions in README.md."
