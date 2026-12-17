# Provision the isolated .venv-fx-lab environment for src/fx_regime_adaptive/.
# Uses --system-site-packages to reuse the machine's CUDA PyTorch/NumPy stack
# while installing hmmlearn, shap, catboost, and tabpfn EXCLUSIVELY inside
# .venv-fx-lab (never into .venv or system Python).

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$venv = Join-Path $repo '.venv-fx-lab'

if (-not (Test-Path $venv)) {
    Write-Host "Creating isolated venv at $venv ..."
    python -m venv --system-site-packages $venv
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed (exit $LASTEXITCODE)" }
}

$py = Join-Path $venv 'Scripts\python.exe'
& $py -m pip install --ignore-installed --no-deps hmmlearn catboost shap tabpfn 2>$null | Out-Null
& $py -m pip install hmmlearn catboost shap tabpfn
if ($LASTEXITCODE -ne 0) { throw "pip install failed (exit $LASTEXITCODE)" }

& $py -c "import hmmlearn, shap, catboost, tabpfn, torch, lightgbm; print('OK:', hmmlearn.__version__, shap.__version__, catboost.__version__, torch.__version__, 'cuda=', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "import check failed" }
