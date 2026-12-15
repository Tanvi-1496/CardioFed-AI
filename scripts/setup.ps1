# One-off setup: virtual environment, Python packages and dashboard packages.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-Gpu]
param([switch]$Gpu)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)

function Invoke-Step([string]$Name, [scriptblock]$Step) {
    Write-Host "== $Name"
    & $Step
    if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE" }
}

$python = ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { Invoke-Step "Create virtual environment" { py -m venv .venv } }
if ($Gpu) {
    Invoke-Step "Install PyTorch for NVIDIA GPUs" {
        & $python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
    }
}
Invoke-Step "Install Python packages" { & $python -m pip install -r requirements-dev.txt }
Invoke-Step "Install dashboard packages" { npm ci --prefix frontend }
Write-Host "Setup finished. Next: prepare a dataset (see README), then run scripts\start.ps1"
