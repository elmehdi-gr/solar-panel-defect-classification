"""Robustness of saved checkpoints under image degradations (no retraining).

Scores the held-out test images after applying blur, brightness change, Gaussian noise or
rotation at several strengths. Writes results/robustness.csv and results/robustness.png.

Usage (project root, .venv active):
    python scripts/robustness.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from src.data import IMAGENET_MEAN, IMAGENET_STD, cache_path  # noqa: E402
from src.models import load_checkpoint  # noqa: E402

# One fold-0 checkpoint per architecture. Partial and full fine-tuning give close
# scores for Swin-B and ConvNeXt-B (results/table_global.csv); the fully fine-tuned version
# is tested here for both.
DEFAULT_CKPTS = {
    "Swin-B full": "checkpoints/swin_base_full_f1_s0_k0.pt",
    "ConvNeXt-B full": "checkpoints/convnext_base_full_f1_s0_k0.pt",
    "ResNeXt-101 partial": "checkpoints/resnext101_partial_f1_s0_k0.pt",
    "DenseNet-201 full": "checkpoints/densenet201_full_f1_s0_k0.pt",
    "Scratch CNN": "checkpoints/scratch_cnn_full_f1_s0_k0.pt",
}

# name -> (levels, label of the level axis)
PERTURBATIONS = {
    "blur": ([0, 1, 2, 4, 6], "Gaussian blur radius (px)"),
    "brightness": ([0.4, 0.6, 1.0, 1.5, 2.0], "brightness factor"),
    "noise": ([0, 0.02, 0.05, 0.1, 0.2], "Gaussian noise std (0-1 scale)"),
    "rotation": ([0, 15, 30, 60, 90], "rotation angle (deg)"),
}


def perturb(img: Image.Image, kind: str, level: float, rng: np.random.Generator) -> Image.Image:
    if kind == "blur":
        return img if level == 0 else img.filter(ImageFilter.GaussianBlur(level))
    if kind == "brightness":
        return ImageEnhance.Brightness(img).enhance(level)
    if kind == "noise":
        if level == 0:
            return img
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = np.clip(a + rng.normal(0, level, a.shape), 0, 1)
        return Image.fromarray((a * 255).astype(np.uint8))
    if kind == "rotation":
        return img.rotate(level, resample=Image.BILINEAR)
    raise ValueError(kind)


def to_tensor(img: Image.Image) -> torch.Tensor:
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1))


@torch.no_grad()
def score(model, images, labels, device, bs=25):
    probs = []
    for i in range(0, len(images), bs):
        x = torch.stack([to_tensor(im) for im in images[i:i + bs]]).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)
        probs.append(logits.float().argmax(1).cpu().numpy())
    pred = np.concatenate(probs)
    return accuracy_score(labels, pred), f1_score(labels, pred, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out", default="results/robustness.csv")
    ap.add_argument("--fig", default="results/robustness.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.splits)
    test = df[df["is_test"]].reset_index(drop=True)
    labels = test["label"].to_numpy()
    base = []
    for p in test["path"]:
        im = Image.open(cache_path(args.cache_dir, p)).convert("RGB").resize((224, 224), Image.BILINEAR)
        base.append(im)
    print(f"{len(base)} test images loaded")

    rows = []
    for name, ckpt in DEFAULT_CKPTS.items():
        if not Path(ckpt).exists():
            print(f"[skip] {name}: {ckpt} not found")
            continue
        model, meta = load_checkpoint(ckpt, device)
        for kind, (levels, _) in PERTURBATIONS.items():
            for lv in levels:
                rng = np.random.default_rng(args.seed)
                imgs = [perturb(im, kind, lv, rng) for im in base]
                acc, f1 = score(model, imgs, labels, device)
                rows.append({"model": name, "perturbation": kind, "level": lv, "accuracy": acc, "f1_macro": f1})
                print(f"{name:16s} {kind:10s} {lv:>5}  acc={acc:.3f}  f1={f1:.3f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)

    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, (kind, (levels, xlabel)) in zip(axs, PERTURBATIONS.items()):
        for name in res["model"].unique():
            g = res[(res.model == name) & (res.perturbation == kind)]
            ax.plot(g["level"], g["f1_macro"], marker="o", label=name)
        ax.set_title(kind)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Test macro-F1")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.fig, dpi=160)
    print(f"\nWrote {args.out} and {args.fig}")


if __name__ == "__main__":
    main()