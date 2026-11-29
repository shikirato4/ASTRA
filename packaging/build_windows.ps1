# Build reproducible de ASTRA para Windows (x64) usando PyInstaller.
# Uso: .\packaging\build_windows.ps1

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "==> Verificando PyInstaller en el entorno Python activo..." -ForegroundColor Cyan
python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "==> PyInstaller no encontrado; instalando con pip..." -ForegroundColor Yellow
    python -m pip install pyinstaller
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo instalar PyInstaller."
    }
}

Write-Host "==> Limpiando directorios previos build/ y dist/..." -ForegroundColor Cyan
if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
if (Test-Path "dist") { Remove-Item -Recurse -Force "dist" }

Write-Host "==> Compilando ejecutable Windows con PyInstaller..." -ForegroundColor Cyan
python -m PyInstaller --clean --noconfirm "packaging\astra.spec"
if ($LASTEXITCODE -ne 0) {
    throw "Falló la compilación con PyInstaller."
}

$ExeFile = Get-ChildItem -Path "dist" -Filter "ASTRA-*-win64.exe" | Select-Object -First 1
if (-not $ExeFile) {
    throw "No se encontró el ejecutable ASTRA-*-win64.exe en dist\."
}

Write-Host "==> Generando dist\SHA256SUMS.txt..." -ForegroundColor Cyan
$Hash = (Get-FileHash -Path $ExeFile.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
$ChecksumLine = "$Hash  $($ExeFile.Name)"
$ChecksumPath = Join-Path $RepoRoot "dist\SHA256SUMS.txt"
Set-Content -Path $ChecksumPath -Value $ChecksumLine -Encoding ascii

Write-Host "==> Ejecutando prueba smoke (--self-check) en modo offscreen..." -ForegroundColor Cyan
$prevQpa = $env:QT_QPA_PLATFORM
$env:QT_QPA_PLATFORM = "offscreen"
try {
    $Proc = Start-Process -FilePath $ExeFile.FullName -ArgumentList "--self-check" -Wait -PassThru -NoNewWindow
    if ($Proc.ExitCode -ne 0) {
        throw "La prueba smoke --self-check falló con código $($Proc.ExitCode)."
    }
} finally {
    if ($null -eq $prevQpa) {
        Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
    } else {
        $env:QT_QPA_PLATFORM = $prevQpa
    }
}

$SizeMiB = [Math]::Round($ExeFile.Length / 1MB, 2)
Write-Host ""
Write-Host "Build completado con éxito:" -ForegroundColor Green
Write-Host "  Ejecutable:  $($ExeFile.FullName) ($SizeMiB MiB)"
Write-Host "  SHA256SUMS:  $ChecksumPath"
Write-Host "  Hash:        $ChecksumLine"
Write-Host "  Self-check:  EXIT CODE 0 (OK)"
