# Run the evaluated setup with another model (e.g. Qwen3.6) and compare it with qwen2.5-coder:14b.
# Same tasks, same seeds, same settings as the evaluated runs; only the model changes.
#
# Usage (project root, Kaggle notebook running with the model pulled, EXTRA_MODELS in cell 1):
#   $env:EDA_OLLAMA_URL = "https://xxxx.trycloudflare.com"
#   powershell -ExecutionPolicy Bypass -File eval\run_model_compare.ps1 -Model qwen3.6:35b-a3b -Tag q36
#
# Writes runs/<Tag>-full-s42..s44 (36 tasks each, settings of abl-full-*), runs/<Tag>-open-s42
# (6 datasets, settings of open-lite-s42) and runs/_compare/<Tag>-vs-qwen25/compare.md.
# Resumable: run the same command again after a tunnel outage (finished tasks are skipped).
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [Parameter(Mandatory = $true)][string]$Tag,
    [int[]]$Seeds = @(42, 43, 44),
    [switch]$SkipOpen
)
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
if (-not $env:EDA_OLLAMA_URL) { throw "Set `$env:EDA_OLLAMA_URL to the Kaggle tunnel URL first." }
$env:EDA_MODEL = $Model

& $py kaggle\health_check.py
if ($LASTEXITCODE -ne 0) { throw "health check failed: is $Model pulled on Kaggle (EXTRA_MODELS in cell 1)?" }

$runs = @()
foreach ($s in $Seeds) {
    $env:EDA_SEED = "$s"
    $id = "$Tag-full-s$s"
    & $py eval\run_eval.py --run-id $id --score
    if ($LASTEXITCODE -ne 0) { throw "run_eval stopped for $id (exit $LASTEXITCODE); run the same command again to resume" }
    $runs += $id
}
Remove-Item Env:EDA_SEED

if (-not $SkipOpen) {
    $env:EDA_OPEN_GUARD_LITE = "1"
    $fileArgs = @()
    foreach ($f in @("synthetic/clinic_messy.xlsx", "synthetic/eu_sales.csv", "synthetic/hr.xlsx",
                     "synthetic/sales.csv", "synthetic/sensors.tsv", "synthetic/transactions.parquet")) {
        $fileArgs += @("--file", $f)
    }
    & $py open_mode.py --run-id "$Tag-open-s42" @fileArgs
    $code = $LASTEXITCODE
    Remove-Item Env:EDA_OPEN_GUARD_LITE
    if ($code -eq 3 -or $code -eq 4) { throw "LLM outage in open mode; run the same command again to resume" }
    if ($code -ne 0) { Write-Warning "open mode: some datasets got no report (exit $code); see the lines above" }
}

& $py eval\compare.py abl-full-v1 abl-full-s43 abl-full-s44 @runs --out "$Tag-vs-qwen25"
Remove-Item Env:EDA_MODEL
Write-Host "Done. Read runs\_compare\$Tag-vs-qwen25\compare.md; open-mode reports are in runs\_reports"
