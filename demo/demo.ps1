# Demo helpers for the video, Windows version of demo.sh. Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File demo\demo.ps1 clear      empty the dashboard (live captures stay in runtime_cleared\)
#   powershell -ExecutionPolicy Bypass -File demo\demo.ps1 restore    load the pre-recorded run of the 5 demo boards into the dashboard
#   powershell -ExecutionPolicy Bypass -File demo\demo.ps1 live-one   run the line live on one board (missing screw: done in 0.1 s)
#   powershell -ExecutionPolicy Bypass -File demo\demo.ps1 live-all   clear everything and run the 5 demo boards live (~7 min with Gemma)
# Extra arguments go to run.py, e.g. "live-all --timeout 600" on a low-RAM laptop.
param([string]$Action = "", [Parameter(ValueFromRemainingArguments = $true)][string[]]$RunArgs = @())
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

# Prefer the project's virtual environment; fall back to whatever "python" is on PATH.
$Python = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
$Run = @("run.py", "--part", "cardboard_board", "--presence", "models\presence_cardboard.json") + $RunArgs

switch ($Action) {
    "clear" {
        if (Test-Path runtime_cleared) { Remove-Item -Recurse -Force runtime_cleared }
        if (Test-Path runtime) { Move-Item runtime runtime_cleared }
        New-Item -ItemType Directory -Force runtime\captures | Out-Null
        "dashboard is empty"
    }
    "restore" {
        if (Test-Path runtime) { Remove-Item -Recurse -Force runtime }
        Copy-Item -Recurse demo\prerun_runtime runtime
        "dashboard now shows the pre-recorded run"
    }
    "live-one" { & $Python @Run --source demo\live; exit $LASTEXITCODE }
    "live-all" {
        if (Test-Path runtime) { Remove-Item -Recurse -Force runtime }
        & $Python @Run --source demo\boards; exit $LASTEXITCODE
    }
    default {
        Get-Content $PSCommandPath | Select-Object -Skip 1 -First 5
        exit 1
    }
}
