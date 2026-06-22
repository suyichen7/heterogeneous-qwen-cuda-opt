$ErrorActionPreference = "Continue"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$ResultsDir = Join-Path $ProjectRoot "results"
$LogFile = Join-Path $ResultsDir "run_scoring_quick.log"
New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
"Quick run started: $(Get-Date -Format s)" | Set-Content -Path $LogFile -Encoding UTF8

function Invoke-Step {
    param(
        [string]$Name,
        [string[]]$StepArgs
    )
    Add-Content -Path $LogFile -Value "`n===== $Name =====" -Encoding UTF8
    Write-Host "Running $Name ..."
    try {
        Push-Location $ProjectRoot
        & $Python @StepArgs 2>&1 | Tee-Object -FilePath $LogFile -Append
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Add-Content -Path $LogFile -Value "STEP FAILED: $Name exit_code=$code" -Encoding UTF8
        } else {
            Add-Content -Path $LogFile -Value "STEP OK: $Name" -Encoding UTF8
        }
    } catch {
        Add-Content -Path $LogFile -Value "STEP EXCEPTION: $Name $($_.Exception.Message)" -Encoding UTF8
    } finally {
        Pop-Location
    }
}

Invoke-Step "collect_env" @("src/collect_env.py")
Invoke-Step "bench_matmul" @("src/bench_matmul.py", "--sizes", "512", "1024", "2048", "--warmup", "2", "--repeat", "5")
Invoke-Step "precision_compare" @("src/precision_compare.py", "--sizes", "512", "1024", "2048", "--warmup", "2", "--repeat", "5")
Invoke-Step "train_mlp" @("src/train_mlp.py", "--num-samples", "12000", "--epochs", "2", "--batch-size", "512")
Invoke-Step "prepare_data" @("src/prepare_data.py", "--lengths", "128", "512", "1024", "2048", "4096", "--samples-per-length", "3")
Invoke-Step "bench_qwen_infer" @("src/bench_qwen_infer.py", "--lengths", "128", "512", "1024", "2048", "4096", "--dtypes", "fp16", "bf16", "--num-samples", "3", "--max-new-tokens", "8")
Invoke-Step "bench_rmsnorm" @("src/bench_rmsnorm.py", "--repeat", "30", "--warmup", "5", "--prefer-standalone")
Invoke-Step "bench_int8_linear" @("src/bench_int8_linear.py", "--repeat", "30", "--warmup", "5")
Invoke-Step "make_plots" @("src/make_plots.py")
Invoke-Step "make_report" @("src/make_report.py")

Add-Content -Path $LogFile -Value "`nQuick run finished: $(Get-Date -Format s)" -Encoding UTF8
Write-Host "Quick scoring run finished. Log: $LogFile"
