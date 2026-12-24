"""Tables and figures required by the brief, built from results/runs (no training).

Produces, in results/:
  table_global.csv        mean +/- std over the 5 folds: accuracy, precision, recall, F1, AUC,
                          parameters (total / trainable), training time, for every model x strategy
  fig_learning_curves.png train/val accuracy and loss (fold 0) for the best strategy of each model
  fig_confusion.png       confusion matrices (summed over the 5 folds, row-normalized)
  fig_roc.png             macro one-vs-rest ROC (fold 0) per model + per-class ROC of the best model

"Best strategy" = highest mean test macro-F1 over the 5 folds.

Usage (project root, .venv active):
    python scripts/make_report_assets.py
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402
from sklearn.preprocessing import label_binarize  # noqa: E402

from src.models import build_model, set_strategy  # noqa: E402

PRETTY = {"resnext101": "ResNeXt-101", "densenet201": "DenseNet-201", "swin_base": "Swin-Base",
          "convnext_base": "ConvNeXt-Base", "scratch_cnn": "Scratch CNN"}
ORDER = ["resnext101", "densenet201", "convnext_base", "swin_base", "scratch_cnn"]


def load_runs(runs_dir: Path):
    """Main grid only: 100% of the training data, seed 0."""
    runs = []
    for f in sorted(runs_dir.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        if m["fraction"] == 1.0 and m["seed"] == 0:
            m["_dir"] = f.parent
            runs.append(m)
    return runs


def count_params(model_name, strategy, partial_fraction):
    net = build_model(model_name, 6, pretrained=False)
    set_strategy(net, model_name, strategy, partial_fraction)
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return total, trainable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--base", default="configs/base.yaml")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pf = yaml.safe_load(open(args.base)).get("partial_unfreeze_fraction", 0.3)

    runs = load_runs(Path(args.runs_dir))
    rows = [{"model": m["model"], "strategy": m["strategy"], "fold": m["fold"],
             "accuracy": m["test"]["accuracy"], "precision": m["test"]["precision_macro"],
             "recall": m["test"]["recall_macro"], "f1": m["test"]["f1_macro"],
             "auc": m["test"]["auc_macro"], "time_s": m["train_time_s"]} for m in runs]
    df = pd.DataFrame(rows)
    print(f"{len(df)} main-grid runs found (expected 65)")

    # ---- global table ----
    g = df.groupby(["model", "strategy"])
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
    table = []
    for (model, strat), r in mean.iterrows():
        total, trainable = count_params(model, strat, pf)
        row = {"model": PRETTY[model], "strategy": strat, "n_folds": int(g.size()[(model, strat)])}
        for k in ["accuracy", "precision", "recall", "f1", "auc"]:
            row[k] = round(r[k], 4)
            row[k + "_std"] = round(std.loc[(model, strat), k], 4)
        row.update(params_total_M=round(total / 1e6, 2), params_trainable_M=round(trainable / 1e6, 2),
                   train_time_s=round(r["time_s"], 1))
        table.append(row)
    tdf = pd.DataFrame(table)
    tdf["_o"] = tdf["model"].map({PRETTY[k]: i for i, k in enumerate(ORDER)})
    tdf = tdf.sort_values(["_o", "f1"], ascending=[True, False]).drop(columns="_o")
    tdf.to_csv(out / "table_global.csv", index=False)
    print(tdf[["model", "strategy", "accuracy", "precision", "recall", "f1", "auc",
               "params_total_M", "params_trainable_M", "train_time_s"]].to_string(index=False))

    best = {m: mean.loc[m]["f1"].idxmax() for m in ORDER if m in mean.index.get_level_values(0)}
    print("best strategy per model:", best)

    def run_for(model, fold):
        return next(r for r in runs if r["model"] == model and r["strategy"] == best[model] and r["fold"] == fold)

    models = list(best)

    # ---- learning curves (fold 0) ----
    fig, axs = plt.subplots(2, len(models), figsize=(3.4 * len(models), 6), sharex=False)
    for j, m in enumerate(models):
        h = run_for(m, 0)["history"]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axs[0, j].plot(ep, h["train_acc"], label="train")
        axs[0, j].plot(ep, h["val_acc"], label="validation")
        axs[1, j].plot(ep, h["train_loss"], label="train")
        axs[1, j].plot(ep, h["val_loss"], label="validation")
        axs[0, j].set_title(f"{PRETTY[m]} ({best[m]})", fontsize=9)
        axs[1, j].set_xlabel("epoch")
    axs[0, 0].set_ylabel("accuracy")
    axs[1, 0].set_ylabel("loss")
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_learning_curves.png", dpi=150)
    plt.close(fig)

    # ---- confusion matrices (summed over folds) ----
    classes = runs[0]["class_names"]
    fig, axs = plt.subplots(1, len(models), figsize=(3.9 * len(models), 4.2))
    for ax, m in zip(np.atleast_1d(axs), models):
        cm = sum(np.array(r["test"]["confusion_matrix"]) for r in runs
                 if r["model"] == m and r["strategy"] == best[m])
        n = cm / cm.sum(1, keepdims=True)
        ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for k in range(len(classes)):
                ax.text(k, i, f"{n[i, k]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if n[i, k] > 0.5 else "black")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=6)
        ax.set_yticklabels(classes, fontsize=6)
        ax.set_title(f"{PRETTY[m]} ({best[m]})", fontsize=8)
        ax.set_xlabel("predicted", fontsize=7)
    np.atleast_1d(axs)[0].set_ylabel("true", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_confusion.png", dpi=150)
    plt.close(fig)

    # ---- ROC curves (fold 0) ----
    grid = np.linspace(0, 1, 200)

    def class_rocs(model):
        d = np.load(run_for(model, 0)["_dir"] / "preds.npz")
        y = label_binarize(d["y_true"], classes=range(len(classes)))
        curves = []
        for c in range(len(classes)):
            fpr, tpr, _ = roc_curve(y[:, c], d["y_prob"][:, c])
            curves.append((fpr, tpr, auc(fpr, tpr)))
        return curves

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    best_model = max(models, key=lambda m: mean.loc[(m, best[m])]["f1"])
    for m in models:
        cv = class_rocs(m)
        macro = np.mean([np.interp(grid, f, t) for f, t, _ in cv], axis=0)
        a1.plot(grid, macro, label=f"{PRETTY[m]} ({best[m]}), AUC={np.mean([a for *_, a in cv]):.3f}")
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(title="Macro-average ROC (one-vs-rest, fold 0, test set)", xlabel="false positive rate",
           ylabel="true positive rate")
    a1.legend(fontsize=7, loc="lower right")
    for c, (f, t, a) in enumerate(class_rocs(best_model)):
        a2.plot(f, t, label=f"{classes[c]} (AUC={a:.3f})")
    a2.plot([0, 1], [0, 1], "k--", lw=0.8)
    a2.set(title=f"Per-class ROC: {PRETTY[best_model]} ({best[best_model]})", xlabel="false positive rate")
    a2.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_roc.png", dpi=150)
    plt.close(fig)
    print(f"\nWrote table_global.csv, fig_learning_curves.png, fig_confusion.png, fig_roc.png in {out}")


if __name__ == "__main__":
    main()