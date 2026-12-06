param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$executable = (Get-Command $Python -CommandType Application -ErrorAction Stop).Source
Push-Location -LiteralPath $PSScriptRoot
try {
    & $executable -E -s -B -X utf8 -m src.experiment.run_sim
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
