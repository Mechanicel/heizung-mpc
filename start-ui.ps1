# Startet die Oberfläche von heizung-mpc.
# Setzt die virtuelle Umgebung außerhalb des Projektordners (der liegt in OneDrive),
# damit `uv run` keine .venv im Projekt anlegt. Aufruf aus PowerShell:
#   .\start-ui.ps1
# Falls Skripte gesperrt sind:
#   powershell -ExecutionPolicy Bypass -File .\start-ui.ps1
$ErrorActionPreference = "Stop"
$env:UV_PROJECT_ENVIRONMENT = Join-Path $env:USERPROFILE ".venvs\heizung-mpc"
$env:PYTHONPYCACHEPREFIX = Join-Path $env:LOCALAPPDATA "pycache"
Set-Location -Path $PSScriptRoot
uv run --extra ui heizung-mpc ui
