"""How much augmentation is enough? Table and figure for the target sweep (no training).

Training images per class and fold (real photos + copies), everything else identical:
    0     real photos only     results\\sweep\\t0     (same split, same training length)
    300   results\\sweep\\t300   (run_target_sweep.ps1)
    500   results\\runs          (the main grid, run_experiments.ps1)
    800   results\\sweep\\t800   (run_target_sweep.ps1)
Only the folds that exist at EVERY target are compared, so all points use the same folds.
All runs are scored on the same 125 test images.

    python scripts/analyze_target_sweep.py
    python scripts/analyze_target_sweep.py --no-aug-dir results\\sweep\\t0

Writes results/target_sweep.csv (one row per model x target) and results/fig_target_sweep.png.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUN_RE = re.compile(r"^(?P<model>.+)_(?P<strategy>extract|partial|full)_f1_s0_k(?P<fold>\d+)$")
PRETTY = {"convnext_base": "ConvNeXt-Base (full)", "scratch_cnn": "Scratch CNN"}
COLORS = {"convnext_base": "#257de0", "scratch_cnn": "#00b894"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-aug-dir", default="results/sweep/t0",
                    help="runs on the real photos only, same split and training length (target 0)")
    ap.add_argument("--models", nargs="+", default=["convnext_base:full", "scratch_cnn:full"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    df = pd.read_csv("data/splits.csv")
    test = df[df["is_test"].astype(bool)].reset_index(drop=True)
    classes = test.drop_duplicates("label").sort_values("label")["class_name"].tolist()
    weak = [c for c in ("Electrical-damage", "Physical-Damage") if c in classes]

    dirs = {0: Path(args.no_aug_dir), 500: Path("results/runs")}
    for d in Path("results/sweep").glob("t*"):
        if d.name[1:].isdigit():
            dirs[int(d.name[1:])] = d
    wanted = {tuple(m.split(":")) for m in args.models}

    rows = []
    for t, d in sorted(dirs.items()):
        if not d.exists():
            print(f"[skip] target {t}: {d} not found")
            continue
        for f in d.glob("*/metrics.json"):
            m = RUN_RE.match(f.parent.name)
            if not m or (m["model"], m["strategy"]) not in wanted or not (f.parent / "preds.npz").exists():
                continue
            pr = np.load(f.parent / "preds.npz")
            y, p = pr["y_true"], pr["y_prob"].argmax(1)
            if len(y) != len(test) or not (y == test["label"].values).all():
                raise SystemExit(f"{f.parent}: predictions do not match the test order of data/splits.csv")
            rec = recall_score(y, p, labels=list(range(len(classes))), average=None, zero_division=0)
            meta = json.loads(f.read_text())
            rows.append({"target": t, "model": m["model"], "fold": int(m["fold"]),
                         "f1": f1_score(y, p, average="macro"), "acc": float((y == p).mean()),
                         "min_recall": rec.min(), **{f"recall_{c}": rec[classes.index(c)] for c in weak},
                         "epochs": meta.get("epochs_run"), "time_min": meta.get("train_time_s", np.nan) / 60})
    runs = pd.DataFrame(rows)
    if runs.empty:
        raise SystemExit("No sweep run found.")

    out_rows = []
    for mdl, g in runs.groupby("model"):
        folds = set.intersection(*(set(x["fold"]) for _, x in g.groupby("target")))
        g = g[g["fold"].isin(folds)]
        for t, x in g.groupby("target"):
            out_rows.append({"model": mdl, "target": t, "folds": ",".join(map(str, sorted(folds))),
                             "f1": x.f1.mean(), "f1_std": x.f1.std(), "acc": x.acc.mean(),
                             "min_recall": x.min_recall.mean(),
                             **{f"recall_{c}": x[f"recall_{c}"].mean() for c in weak},
                             "epochs": x.epochs.mean(), "time_min": x.time_min.mean()})
    tab = pd.DataFrame(out_rows).sort_values(["model", "target"])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    tab.round(4).to_csv(Path(args.out) / "target_sweep.csv", index=False)
    pd.set_option("display.width", 200)
    print("Training images per class and fold -> macro-F1 on the 125 test images (same folds at every target):")
    print(tab.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for mdl, x in tab.groupby("model"):
        c = COLORS.get(mdl, "#444444")
        ax[0].errorbar(x.target, x.f1, yerr=x.f1_std, marker="o", color=c, capsize=3,
                       label=f"{PRETTY.get(mdl, mdl)} (folds {x.folds.iloc[0]})")
        ax[1].plot(x.target, x.min_recall, marker="o", color=c, label=PRETTY.get(mdl, mdl))
    ax[0].set_ylabel("macro-F1 (mean +- std over folds)")
    ax[1].set_ylabel("recall of the weakest class")
    for a in ax:
        a.set_xlabel("training images per class and fold (0 = real photos only)")
        a.set_xticks(sorted(tab.target.unique()))
        a.grid(color="#e6e6e6")
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("How much augmentation? (original photos only, 125 test images)", fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(args.out) / "fig_target_sweep.png", dpi=170)
    print(f"\nWrote {Path(args.out) / 'target_sweep.csv'} and fig_target_sweep.png")


if __name__ == "__main__":
    main()
