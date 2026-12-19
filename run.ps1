# Start RAG Code Reviewer on Windows (PowerShell)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv")) {
    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt
}
if (-not (Test-Path ".env")) { Copy-Item .env.example .env }
.\.venv\Scripts\python -m backend.main
