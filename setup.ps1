# Creates a project-local virtual environment (.venv) and installs dependencies.
# Usage (from the project folder, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1            # core + optional torch CPU
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1 -NoTorch   # core only (GRU + video page disabled)
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1 -NoVideo   # skip the video vehicle-speed page
param(
    [string]$Python = "",
    [switch]$NoTorch,
    [switch]$NoVideo
)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if ($Python -eq "") {
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "py -3.11",
        "python"
    )
    foreach ($c in $candidates) {
        if ($c -like "*.exe") { if (Test-Path $c) { $Python = $c; break } }
        else { $Python = $c; break }
    }
}
Write-Host "Using base interpreter: $Python"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating .venv ..."
    if ($Python -like "py *") { & py -3.11 -m venv .venv } else { & $Python -m venv .venv }
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host "Upgrading pip ..."
& $venvPy -m pip install --upgrade pip --progress-bar off
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

Write-Host "Installing core requirements ..."
& $venvPy -m pip install -r requirements.txt --progress-bar off
if ($LASTEXITCODE -ne 0) { throw "core requirements install failed" }

if (-not $NoTorch) {
    Write-Host "Installing optional torch (CPU wheel) ..."
    & $venvPy -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu --progress-bar off
    if ($LASTEXITCODE -ne 0) { Write-Warning "torch install failed; the GRU model will be skipped (pipeline still works)." }
}

if (-not $NoTorch -and -not $NoVideo) {
    Write-Host "Installing optional video page packages (torchvision CPU, ultralytics, opencv) ..."
    & $venvPy -m pip install torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu --progress-bar off
    if ($LASTEXITCODE -eq 0) { & $venvPy -m pip install -r requirements-video.txt --progress-bar off }
    if ($LASTEXITCODE -ne 0) { Write-Warning "video packages failed; the Video Speed page will be disabled (rest works)." }
    else { Write-Host "Detector weights (yolov8n.pt, ~6 MB) download to modelsision on first use." }
}

& $venvPy -c "import numpy, pandas, sklearn, streamlit, plotly, huggingface_hub; print('core OK')"
Write-Host "Done. Run:  .\.venv\Scripts\python.exe run_pipeline.py"
