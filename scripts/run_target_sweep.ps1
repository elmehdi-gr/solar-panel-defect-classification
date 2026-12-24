# How much augmentation is enough? Trains the same models with different numbers of training images
# per class (real photos + copies), everything else identical to the main grid:
#
#   target   training images per fold   copies per Physical-Damage photo (57 real per fold)
#   0        the real photos only        0      (results\sweep\t0, trained on data\splits.csv)
#   300      1 800                       ~4
#   500      3 000                       ~8     (the main grid, run_experiments.ps1)
#   800      4 800                       ~13
#
#   .\scripts\run_target_sweep.ps1                  # targets 300 and 800, 2 models, folds 0-2: 12 runs (~3 h)
#   .\scripts\run_target_sweep.ps1 -Folds 0         # quick look: 4 runs (~1 h)
#   .\scripts\run_target_sweep.ps1 -Targets 300,800,1200
# Then:  python scripts/analyze_target_sweep.py
#
# The copies of one photo do not depend on the target (augment_dataset.py: copy n of a photo is always
# the same image), so every target shares data\augmented and data\cache; only the split CSV differs:
# data\splits_aug_t<target>.csv. Results go to results\sweep\t<target>\<run_id>\ and checkpoints are
# deleted after each successful run (pass -KeepCheckpoints to keep them).
# Record: configs\sweep\*.yaml, results\logs\sweep_t<target>_<run>.log, results\logs\run_target_sweep_history.csv
param(
    [int[]]$Targets = @(300, 800),
    [int[]]$Folds = @(0, 1, 2),
    [string[]]$Models = @("convnext_base:full", "scratch_cnn:full"),
    [int]$Epochs = 50, [int]$Patience = 10,
    [int]$ScratchEpochs = 100, [int]$ScratchPatience = 20,
    [switch]$KeepCheckpoints
)
$ErrorActionPreference = "Stop"

if (-not (Test-Path "configs\base.yaml")) {
    Write-Host "Run this from the repository root (current: $((Get-Location).Path))" -ForegroundColor Red; exit 1
}
foreach ($p in "data\splits.csv", "configs\base.yaml") {
    if (-not (Test-Path $p)) { Write-Host "Missing ${p}: it is part of the repository." -ForegroundColor Red; exit 1 }
}
$cuda = python -c "import torch; print(torch.cuda.is_available())"
if ($cuda -ne "True") {
    Write-Host "PyTorch does not see the GPU (torch.cuda.is_available() = $cuda). Activate the .venv." -ForegroundColor Red; exit 1
}

# ---------- data: one split CSV per target (copies made once, shared) ----------
$ErrorActionPreference = "Continue"     # progress bars go to stderr: not an error
foreach ($t in $Targets) {
    $csv = "data\splits_aug_t$t.csv"
    if (-not (Test-Path $csv)) {
        Write-Host "Target ${t}: making the copies and $csv" -ForegroundColor Cyan
        python scripts/augment_dataset.py --target-train $t --out-splits $csv --results "results/sweep/t$t"
        if ($LASTEXITCODE -ne 0) { Write-Host "augment_dataset.py failed for target $t" -ForegroundColor Red; exit 1 }
    }
    python scripts/build_cache.py --splits $csv
    if ($LASTEXITCODE -ne 0) { Write-Host "build_cache.py failed for target $t" -ForegroundColor Red; exit 1 }
}
$ErrorActionPreference = "Stop"

$plan = @()
foreach ($t in $Targets) { foreach ($ms in $Models) { foreach ($k in $Folds) {
    $m, $st = $ms.Split(":")
    if (-not $st) { Write-Host "Write models as model:strategy, e.g. convnext_base:full" -ForegroundColor Red; exit 1 }
    $plan += , @($t, $m, $st, $k)
} } }

New-Item -ItemType Directory -Force configs\sweep, results\logs | Out-Null
$history = "results\logs\run_target_sweep_history.csv"
if (-not (Test-Path $history)) {
    "started,finished,minutes,target,run_id,status,exit_code,config" | Set-Content $history -Encoding utf8
}
$env:PYTHONUNBUFFERED = "1"
Write-Host "`n$($plan.Count) runs planned. Started $(Get-Date -Format 'yyyy-MM-dd HH:mm')`n"

$i = 0
foreach ($r in $plan) {
    $i++
    $t, $m, $st, $k = $r
    $ep, $pa = if ($m -eq "scratch_cnn") { $ScratchEpochs, $ScratchPatience } else { $Epochs, $Patience }
    $runId = "${m}_${st}_f1_s0_k${k}"            # same naming as src/train.py
    $cfg = "configs\sweep\t${t}_${m}_${st}_k${k}.yaml"
    @("model: $m", "strategy: $st", "fraction: 1.0", "seed: 0", "fold: $k",
      "epochs: $ep", "patience: $pa", "splits_csv: data/splits_aug_t$t.csv",
      "results_dir: results/sweep/t$t", "checkpoint_dir: checkpoints/sweep/t$t") | Set-Content $cfg -Encoding ascii

    if (Test-Path "results\sweep\t$t\$runId\metrics.json") {
        Write-Host "[$i/$($plan.Count)] target $t / $runId already done, skipped"; continue
    }
    $log = "results\logs\sweep_t${t}_${runId}.log"
    $start = Get-Date
    Write-Host "[$i/$($plan.Count)] target $t / $runId  (max $ep epochs, patience $pa)  started $($start.ToString('HH:mm'))" -ForegroundColor Cyan
    "# target $t / $runId  config=$cfg  started $start" | Set-Content $log -Encoding utf8
    $ErrorActionPreference = "Continue"
    cmd /c "python -m src.train --config `"$cfg`" 2>&1" | ForEach-Object {
        $_
        Add-Content -Path $log -Value $_ -Encoding utf8
    }
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    $end = Get-Date
    $min = [math]::Round(($end - $start).TotalMinutes, 1)
    $ok = $code -eq 0 -and (Test-Path "results\sweep\t$t\$runId\metrics.json") -and (Test-Path "results\sweep\t$t\$runId\preds.npz")
    $status = if ($ok) { "done" } else { "FAILED" }
    "$($start.ToString('s')),$($end.ToString('s')),$min,$t,$runId,$status,$code,$cfg" | Add-Content $history -Encoding utf8
    if (-not $ok) {
        Write-Host "  FAILED (exit code $code) after $min min. See $log. Continuing with the next run." -ForegroundColor Red
        continue
    }
    Write-Host "  done in $min min" -ForegroundColor Green
    $ckpt = "checkpoints\sweep\t$t\$runId.pt"
    if (-not $KeepCheckpoints -and (Test-Path $ckpt)) { Remove-Item $ckpt }
}
Write-Host "`nFinished $(Get-Date -Format 'yyyy-MM-dd HH:mm'). History: $history"
Write-Host "Now run:  python scripts/analyze_target_sweep.py"
