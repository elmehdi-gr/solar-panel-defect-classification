"""Data-efficiency study: table and figure from results/runs (no training).

Reads every fold-0 run of the chosen setups at the fractions 0.1 / 0.25 / 0.5 / 1.0 and seeds 0-2
(written by scripts/run_efficiency.ps1; the 100 % / seed 0 runs come from run_experiments.ps1).

Produces, in results/:
  table_data_efficiency.csv   per setup x fraction: real training photos, training images (with
                              augmented copies), test macro-F1 and accuracy (mean +- std over seeds),
                              epochs run, training time
  fig_data_efficiency.png     test macro-F1 vs fraction of the training photos, mean +- std band

A fraction samples REAL photos (stratified, seeded) and keeps only their augmented copies,
so the x axis is the number of labelled photos actually used.

Usage (project root, .venv active):
    python scripts/analyze_efficiency.py
    python scripts/analyze_efficiency.py --setups convnext_base:full swin_base:partial scratch_cnn:full
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PRETTY = {"resnext101": "ResNeXt-101", "densenet201": "DenseNet-201", "swin_base": "Swin-Base",
          "convnext_base": "ConvNeXt-Base", "scratch_cnn": "Scratch CNN"}
# categorical slots 1-3, validated for colour-vision deficiency; markers + direct labels as
# secondary encoding (two of the three are below 3:1 contrast on white)
COLORS = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "^"]


def real_train_photos(splits_csv, fold=0):
    """Number of real (non-augmented) training photos in the given fold."""
    df = pd.read_csv(splits_csv)
    real = df[df["is_aug"] == 0] if "is_aug" in df.columns else df
    return int(((real["is_test"] == 0) & (real["fold"] != fold)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--splits", default="data/splits_aug.csv")
    ap.add_argument("--setups", nargs="+",
                    default=["convnext_base:full", "swin_base:partial", "scratch_cnn:full"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    setups = [tuple(s.split(":")) for s in args.setups]

    rows = []
    for f in sorted(Path(args.runs_dir).glob("*/metrics.json")):
        m = json.loads(f.read_text())
        if m["fold"] != 0 or (m["model"], m["strategy"]) not in setups:
            continue
        if m["seed"] not in args.seeds or not any(abs(m["fraction"] - fr) < 1e-9 for fr in args.fractions):
            continue
        cap = m.get("config", {}).get("epochs")
        rows.append({"model": m["model"], "strategy": m["strategy"], "fraction": float(m["fraction"]),
                     "seed": m["seed"], "n_train": m["n_train"],
                     "f1": m["test"]["f1_macro"], "accuracy": m["test"]["accuracy"],
                     "val_f1": m["val"]["f1_macro"], "epochs_run": m["epochs_run"],
                     "best_epoch": m.get("best_epoch"), "hit_cap": cap is not None and m["epochs_run"] >= cap,
                     "train_min": m["train_time_s"] / 60})
    if not rows:
        raise SystemExit(f"No matching fold-0 runs under {args.runs_dir}")
    df = pd.DataFrame(rows)

    # completeness check: every setup x fraction x seed should exist
    missing = [f"{m}_{s}_f{fr:g}_s{sd}_k0" for m, s in setups for fr in args.fractions for sd in args.seeds
               if df[(df.model == m) & (df.strategy == s) & (df.fraction == fr) & (df.seed == sd)].empty]
    if missing:
        print(f"WARNING: {len(missing)} run(s) missing, means use the seeds that exist:")
        for r in missing:
            print("   ", r)

    n_real = real_train_photos(args.splits) if Path(args.splits).exists() else None
    g = df.groupby(["model", "strategy", "fraction"])
    tab = g.agg(seeds=("seed", "count"), n_train=("n_train", "mean"),
                f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                epochs_run=("epochs_run", "mean"), runs_at_epoch_cap=("hit_cap", "sum"),
                train_min=("train_min", "mean")).reset_index()
    if n_real:
        tab.insert(3, "real_photos", (tab["fraction"] * n_real).round().astype(int))
    tab["n_train"] = tab["n_train"].round().astype(int)
    order = {su: i for i, su in enumerate(setups)}
    tab["_o"] = [order[(m, s)] for m, s in zip(tab.model, tab.strategy)]
    tab = tab.sort_values(["_o", "fraction"]).drop(columns="_o")
    tab.round(4).to_csv(out / "table_data_efficiency.csv", index=False)

    # console summary
    print(f"\nTest macro-F1, fold 0, mean +- std over seeds"
          + (f"  (100 % = {n_real} real training photos + augmented copies)" if n_real else ""))
    pv = tab.assign(cell=[f"{a:.3f} +- {b:.3f}" if pd.notna(b) else f"{a:.3f}"
                          for a, b in zip(tab.f1_mean, tab.f1_std)])
    pv["setup"] = [f"{PRETTY.get(m, m)} ({s})" for m, s in zip(pv.model, pv.strategy)]
    print(pv.pivot(index="setup", columns="fraction", values="cell")
            .reindex([f"{PRETTY.get(m, m)} ({s})" for m, s in setups]).to_string())
    capped = df[df.hit_cap]
    if len(capped):
        print("\nRuns that reached the epoch cap without early stopping:",
              ", ".join(f"{r.model}_{r.strategy}_f{r.fraction:g}_s{r.seed}" for r in capped.itertuples()))

    # where does each pretrained setup reach the scratch CNN's 100 % score?
    sc = tab[(tab.model == "scratch_cnn") & (tab.fraction == 1.0)]
    if len(sc):
        ref = sc.f1_mean.iloc[0]
        for m, s in setups:
            if m == "scratch_cnn":
                continue
            t = tab[(tab.model == m) & (tab.strategy == s) & (tab.f1_mean >= ref)]
            if len(t):
                print(f"{PRETTY.get(m, m)} ({s}) matches the scratch CNN trained on 100 % "
                      f"(F1 {ref:.3f}) with {t.fraction.min():.0%} of the training photos")

    # figure
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = sorted(args.fractions)
    ends = []  # direct labels at the right end, pushed apart so they never overlap
    for i, (m, s) in enumerate(setups):
        t = tab[(tab.model == m) & (tab.strategy == s)].set_index("fraction").reindex(xs)
        x = [fr * 100 for fr in xs]
        c = COLORS[i % len(COLORS)]
        ax.fill_between(x, t.f1_mean - t.f1_std.fillna(0), t.f1_mean + t.f1_std.fillna(0),
                        color=c, alpha=0.15, linewidth=0)
        ax.plot(x, t.f1_mean, color=c, linewidth=2, marker=MARKERS[i % len(MARKERS)], markersize=8,
                markeredgecolor="white", markeredgewidth=1.5,
                label=f"{PRETTY.get(m, m)} ({s})", zorder=3)
        last = t.f1_mean.dropna()
        if len(last):
            ends.append([float(last.iloc[-1]), PRETTY.get(m, m), x[-1]])
    ends.sort(key=lambda e: e[0])
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 0.045)
    for y, name, x_end in ends:
        ax.annotate(name, (x_end, y), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#333333")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([fr * 100 for fr in xs])
    if n_real:
        ax.set_xticklabels([f"{fr:.0%}\n({round(fr * n_real)})" for fr in xs])
        ax.set_xlabel("Training photos used (real photos, plus their augmented copies)")
    else:
        ax.set_xticklabels([f"{fr:.0%}" for fr in xs])
        ax.set_xlabel("Fraction of the training photos")
    ax.set_xlim(xs[0] * 100 * 0.85, xs[-1] * 100 * 1.6)
    ax.set_ylabel("Test macro-F1 (fold 0, mean ± std over 3 seeds)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#555555")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_data_efficiency.png", dpi=150)
    print(f"\n-> {out / 'table_data_efficiency.csv'}\n-> {out / 'fig_data_efficiency.png'}")


if __name__ == "__main__":
    main()
