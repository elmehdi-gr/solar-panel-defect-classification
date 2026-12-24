# Data-efficiency study: train on 10 / 25 / 50 / 100 % of the labeled training photos,
# 3 seeds each, fold 0. A fraction samples REAL photos per class (stratified, seeded) and keeps
# only the augmented copies of the sampled photos (src/data.py), so no information from unsampled
# photos leaks in. Validation (fold 0) and test stay the same real images for every fraction.
#
#   .\scripts\run_efficiency.ps1          # 3 setups x 4 fractions x 3 seeds - 3 existing = 33 runs (~3 h)
#   .\scripts\run_efficiency.ps1 -Setups convnext_base:full,swin_base:partial,scratch_cnn:full
#
# Same training length as the main grid: pretrained 50 epochs / patience 10, scratch CNN 100 / 20.
# The 100 % / seed 0 runs already exist from run_experiments.ps1 (fold 0) and are reused.
# Record: configs\efficiency\*.yaml, results\logs\eff_<run>.log, results\logs\run_efficiency_history.csv
param(
    [string[]]$Setups = @("convnext_base:full", "swin_base:partial", "scratch_cnn:full"),
    [double[]]$Fractions = @(0.1, 0.25, 0.5, 1.0),
    [int[]]$Seeds = @(0, 1, 2),
    [int]$Epochs = 50, [int]$Patience = 10,
    [int]$ScratchEpochs = 100, [int]$ScratchPatience = 20
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path "configs\base.yaml")) {
    Write-Host "Run this from the repository root (current: $((Get-Location).Path))" -ForegroundColor Red; exit 1
}
foreach ($p in "data\splits_aug.csv", "data\cache\_aug") {
    if (-not (Test-Path $p)) { Write-Host "Missing ${p}: run the data steps first (see README.md)." -ForegroundColor Red; exit 1 }
}

New-Item -ItemType Directory -Force configs\efficiency, results\logs | Out-Null
$history = "results\logs\run_efficiency_history.csv"
if (-not (Test-Path $history)) {
    "started,finished,minutes,run_id,status,exit_code,config" | Set-Content $history -Encoding utf8
}
$env:PYTHONUNBUFFERED = "1"

$plan = @()
foreach ($su in $Setups) {
    $m, $s = $su.Split(":")
    foreach ($fr in $Fractions) { foreach ($seed in $Seeds) { $plan += , @($m, $s, $fr, $seed) } }
}
Write-Host "$($plan.Count) runs planned (existing ones are skipped). Started $(Get-Date -Format 'yyyy-MM-dd HH:mm')`n"

$i = 0
foreach ($r in $plan) {
    $i++
    $m, $s, $fr, $seed = $r
    $frTxt = [string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0}", $fr)   # 0.1, 0.25, 0.5, 1
    $ep, $pa = if ($m -eq "scratch_cnn") { $ScratchEpochs, $ScratchPatience } else { $Epochs, $Patience }
    $runId = "${m}_${s}_f${frTxt}_s${seed}_k0"            # same naming as src/train.py
    if (Test-Path "results\runs\$runId\metrics.json") {
        Write-Host "[$i/$($plan.Count)] $runId already done, skipped"; continue
    }
    $cfg = "configs\efficiency\eff_${m}_${s}_f${frTxt}_s${seed}.yaml"
    @("model: $m", "strategy: $s", "fraction: $frTxt", "seed: $seed", "fold: 0",
      "epochs: $ep", "patience: $pa") | Set-Content $cfg -Encoding ascii   # ascii: no BOM, YAML-safe

    $log = "results\logs\eff_$runId.log"
    $start = Get-Date
    Write-Host "[$i/$($plan.Count)] $runId  (max $ep epochs, patience $pa)  started $($start.ToString('HH:mm'))" -ForegroundColor Cyan
    "# $runId  config=$cfg  started $start" | Set-Content $log -Encoding utf8
    $ErrorActionPreference = "Continue"
    cmd /c "python -m src.train --config `"$cfg`" 2>&1" | ForEach-Object {
        $_
        Add-Content -Path $log -Value $_ -Encoding utf8
    }
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    $end = Get-Date
    $min = [math]::Round(($end - $start).TotalMinutes, 1)
    $status = if ($code -eq 0 -and (Test-Path "results\runs\$runId\metrics.json")) { "done" } else { "FAILED" }
    "$($start.ToString('s')),$($end.ToString('s')),$min,$runId,$status,$code,$cfg" | Add-Content $history -Encoding utf8
    if ($status -eq "FAILED") {
        Write-Host "  FAILED (exit code $code) after $min min. See $log" -ForegroundColor Red
    } else { Write-Host "  done in $min min" -ForegroundColor Green }
}
Write-Host "`nFinished $(Get-Date -Format 'yyyy-MM-dd HH:mm'). History: $history"
