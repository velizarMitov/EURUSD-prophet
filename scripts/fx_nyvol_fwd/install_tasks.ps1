# Install the fx_nyvol_fwd scheduled tasks (EURUSD MLP + GBPUSD LightGBM NY range).
#
#   EURUSDProphet-FXNYForecast  Mon-Fri 16:06 Sofia (after 14:00 Berlin closes)
#   EURUSDProphet-FXNYSettle    Mon-Fri 23:06 Sofia (after 21:00 Berlin closes)

param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) { $python = $cmdPy.Source } else { throw "python not found: $python" }
}
$logDir = Join-Path $repo 'research_models\fx_nyvol_fwd'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$defs = @(
    @{ Name = 'EURUSDProphet-FXNYForecast'; Time = '16:06'; Mode = 'forecast' },
    @{ Name = 'EURUSDProphet-FXNYSettle';   Time = '23:06'; Mode = 'settle' }
)
foreach ($d in $defs) {
    $log = Join-Path $logDir ($d.Name + '.log')
    $tr = "cmd.exe /c `"cd /d `"$repo`" && set PYTHONIOENCODING=utf-8 && `"$python`" -m src.fx_nyvol_fwd.live --pass $($d.Mode) >> `"$log`" 2>&1`""
    $args = @('/Create', '/F', '/TN', $d.Name, '/TR', $tr, '/SC', 'WEEKLY', '/D', 'MON,TUE,WED,THU,FRI', '/ST', $d.Time)
    if ($DryRun) {
        Write-Output ("DRY RUN schtasks.exe {0}" -f ($args -join ' '))
    } else {
        & schtasks.exe @args | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "schtasks failed for $($d.Name) (exit $LASTEXITCODE)" }
        Write-Output "installed $($d.Name)"
    }
}
