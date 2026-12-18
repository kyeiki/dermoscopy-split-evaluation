# run_queue.ps1 - menjalankan antrean revisi lengkap (42 run, satu job pada satu waktu).
# Keluaran konsol disalin ke results\leak_v2\console_<waktu>.log.
# Aman dijalankan ulang kapan saja: run yang sudah selesai dilompati (resume-safe).
param(
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "venv belum ada. Jalankan setup_env.ps1 dulu."; exit 1 }
New-Item -ItemType Directory -Force -Path "results\leak_v2" | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = "results\leak_v2\console_$stamp.log"

# jaga agar PC tidak tertidur selama proses berjalan (berlaku selama proses ini hidup).
# Perbaikan 17 Des 2026, dari antrean di PC laboratorium: Windows PowerShell 5.1 mengubah literal
# 0x80000003 menjadi Int32 negatif, sehingga panggilan bertipe uint melempar kesalahan; karena itu
# nilainya ditulis sebagai [uint32] desimal. Away Mode (0x80000003) tidak tersedia di semua PC dan
# di sana panggilan mengembalikan 0 tanpa mendaftar apa pun, jadi hanya
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED yang dipakai dan nilai baliknya diperiksa.
$ES_CONTINUOUS = [uint32]2147483648        # 0x80000000
$ES_SYSTEM_REQUIRED = [uint32]1            # 0x00000001
$wakeup = $null
try {
    Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices;
public static class SleepGuard {
    [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
    $prev = [SleepGuard]::SetThreadExecutionState([uint32]($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED))
    if ($prev -eq [uint32]0) {
        Write-Host "Sleep guard TIDAK terpasang (SetThreadExecutionState mengembalikan 0): pastikan PC tidak disetel tidur." -ForegroundColor Yellow
    } else {
        $wakeup = $true
        Write-Host "Sleep guard aktif (PC tidak akan tidur selama antrean berjalan)."
    }
} catch { Write-Host "Sleep guard gagal dipasang: $($_.Exception.Message)  Pastikan PC tidak disetel tidur." -ForegroundColor Yellow }

$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

Write-Host "Mulai: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  | log konsol: $log"
& $py scripts\33_leakage_v2.py run @ExtraArgs 2>&1 | Tee-Object -FilePath $log
Write-Host "Selesai: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  (exit code $LASTEXITCODE)"

if ($wakeup) { [void][SleepGuard]::SetThreadExecutionState($ES_CONTINUOUS) }
