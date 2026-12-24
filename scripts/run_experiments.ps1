# Main training grid: 873 photos, training folds balanced with augmented copies.
# Run from the repository root with the .venv active, AFTER:
#   augment_dataset.py, build_cache.py --splits data/splits_aug.csv
#
#   .\scripts\run_experiments.ps1                         # everything: 5 folds x (4 models x 3 strategies + scratch CNN) = 65 runs
#   .\scripts\run_experiments.ps1 -Folds 0                # fold 0 only (13 runs): do this first
#   .\scripts\run_experiments.ps1 -Folds 1,2,3,4          # the remaining folds later
#   .\scripts\run_experiments.ps1 -Models convnext_base,swin_base -Strategies partial,full
#
# Training length:
#   pretrained models : up to 50 epochs, early stopping patience 10
#   scratch CNN       : up to 100 epochs, early stopping patience 20
#
# Record of what ran:
#   configs\main\*.yaml              one config per run (exactly what was trained)
#   results\logs\<run_id>.log      full console output of each run
#   results\logs\run_experiments_history.csv  start, end, minutes, status and exit code of every run
#   results\runs\<run_id>\metrics.json + preds.npz, checkpoints\<run_id>.pt
# Disk: a checkpoint is up to ~350 MB (65 runs = ~20 GB). Only the fold-0 checkpoints are used later
# (robustness.py, make_gradcam_figures.py, the app), so the other folds' checkpoints are deleted after
# each successful run. Pass -KeepAllCheckpoints to keep them all.
# Finished runs are skipped, so the script can be stopped (Ctrl+C) and restarted.
param(
    [int[]]$Folds = @(0, 1, 2, 3, 4),
    [string[]]$Models = @("convnext_base", "swin_base", "resnext101", "densenet201", "scratch_cnn"),
    [string[]]$Strategies = @("partial", "full", "extract"),
    [int]$Epochs = 50, [int]$Patience = 10,
    [int]$ScratchEpochs = 100, [int]$ScratchPatience = 20,
    [switch]$KeepAllCheckpoints
)
$ErrorActionPreference = "Stop"

# ---------- pre-flight checks ----------
if (-not (Test-Path "configs\base.yaml")) {
    Write-Host "Run this from the repository root (current: $((Get-Location).Path))" -ForegroundColor Red; exit 1
}
foreach ($p in "data\splits_aug.csv", "data\cache\_aug", "configs\base.yaml") {
    if (-not (Test-Path $p)) {
        Write-Host "Missing $p. Run the data steps first (see the header of this script)." -ForegroundColor Red; exit 1
    }
}
$classes = (Get-ChildItem data\raw -Directory).Name
if ($classes.Count -ne 6) {
    Write-Host "data\raw has $($classes.Count) class folders ($($classes -join ', ')), expected 6." -ForegroundColor Red; exit 1
}
$real = python -c "import pandas as pd; d = pd.read_csv('data/splits_aug.csv'); print(int((~d['is_aug'].astype(bool)).sum()))"
if ($real -ne "873") {
    Write-Host "data\splits_aug.csv has $real real photos, expected 873." -ForegroundColor Red; exit 1
}
$cuda = python -c "import torch; print(torch.cuda.is_available())"
if ($cuda -ne "True") {
    Write-Host "PyTorch does not see the GPU (torch.cuda.is_available() = $cuda). Activate the .venv." -ForegroundColor Red; exit 1
}
$freeGB = [math]::Round((Get-PSDrive (Get-Location).Drive.Name).Free / 1GB, 1)
Write-Host "Free disk space: $freeGB GB (a checkpoint is up to ~350 MB; only fold-0 checkpoints are kept)"
if ($freeGB -lt 5) { Write-Host "Less than 5 GB free: free some space first (fold-0 checkpoints need ~4 GB)." -ForegroundColor Red; exit 1 }

New-Item -ItemType Directory -Force configs\main, results\logs | Out-Null
$history = "results\logs\run_experiments_history.csv"
if (-not (Test-Path $history)) {
    "started,finished,minutes,run_id,status,exit_code,config" | Set-Content $history -Encoding utf8
}
$env:PYTHONUNBUFFERED = "1"   # so the log shows each epoch as it happens

# ---------- the grid ----------
$plan = @()
foreach ($k in $Folds) {
    foreach ($m in $Models) {
        $strats = if ($m -eq "scratch_cnn") { @("full") } else { $Strategies }
        foreach ($s in $strats) { $plan += , @($k, $m, $s) }
    }
}
Write-Host "$($plan.Count) runs planned. Folds: $($Folds -join ','). Started $(Get-Date -Format 'yyyy-MM-dd HH:mm')`n"

$i = 0
foreach ($r in $plan) {
    $i++
    $k, $m, $s = $r
    $ep, $pa = if ($m -eq "scratch_cnn") { $ScratchEpochs, $ScratchPatience } else { $Epochs, $Patience }
    $runId = "${m}_${s}_f1_s0_k${k}"            # same naming as src/train.py
    $cfg = "configs\main\${m}_${s}_k${k}.yaml"
    @("model: $m", "strategy: $s", "fraction: 1.0", "seed: 0", "fold: $k",
      "epochs: $ep", "patience: $pa") | Set-Content $cfg -Encoding ascii

    if (Test-Path "results\runs\$runId\metrics.json") {
        Write-Host "[$i/$($plan.Count)] $runId already done, skipped"
        continue
    }
    $log = "results\logs\$runId.log"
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
        Write-Host "  FAILED (exit code $code) after $min min. See $log. Continuing with the next run." -ForegroundColor Red
    } else {
        Write-Host "  done in $min min" -ForegroundColor Green
        $ckpt = "checkpoints\$runId.pt"
        if ($k -ne 0 -and -not $KeepAllCheckpoints -and (Test-Path $ckpt)) { Remove-Item $ckpt }
    }
}
Write-Host "`nFinished $(Get-Date -Format 'yyyy-MM-dd HH:mm'). History: $history"
Write-Host "Tables and figures:  python scripts/make_report_assests.py"
