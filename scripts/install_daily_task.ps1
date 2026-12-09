# Install the daily EUR/USD prediction logger task.
#
#   EURUSDProphet-DailyPredict   Mon-Fri at 00:35 local (Sofia)
#
# Runs src.daily_predict_logger once per trading weekday after the daily bar closes so
# results/prediction_log.csv and the forward paper-trading ledgers stay current without
# requiring manual Refresh clicks. Output: research_models\daily_predict\EURUSDProphet-DailyPredict.log.

param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) { $python = $cmdPy.Source } else { throw "python not found: $python" }
}
$logDir = Join-Path $repo 'research_models\daily_predict'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir 'EURUSDProphet-DailyPredict.log'

$name = 'EURUSDProphet-DailyPredict'
$tr = "cmd.exe /c `"cd /d `"$repo`" && set PYTHONIOENCODING=utf-8 && `"$python`" -m src.daily_predict_logger >> `"$log`" 2>&1`""
$args = @('/Create', '/F', '/TN', $name, '/TR', $tr, '/SC', 'WEEKLY', '/D', 'MON,TUE,WED,THU,FRI', '/ST', '00:35')
if ($DryRun) {
    Write-Output ("DRY RUN ({0} chars) schtasks.exe {1}" -f $tr.Length, ($args -join ' '))
    return
}
& schtasks.exe @args | Out-Null
if ($LASTEXITCODE -ne 0) { throw "schtasks failed for $name (exit $LASTEXITCODE)" }
Write-Output "installed $name"
