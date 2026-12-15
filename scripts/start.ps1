# Start the API (port 8000) and the dashboard (port 5173). Press Ctrl+C to stop both.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)
$api = Start-Process ".venv\Scripts\python.exe" "-m uvicorn backend.main:app --port 8000" -NoNewWindow -PassThru
try { npm run dev --prefix frontend }
finally { if (-not $api.HasExited) { taskkill /PID $api.Id /T /F | Out-Null } }
