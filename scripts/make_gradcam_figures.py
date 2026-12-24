"""Grad-CAM figures for the paper: confident correct examples per class, and the model's errors.

Usage (project root, .venv active):
    python scripts/make_gradcam_figures.py
    python scripts/make_gradcam_figures.py --ckpt checkpoints/swin_base_partial_f1_s0_k0.pt

Check the heatmaps by eye before using them: they should light up on the soiling or damage,
not on the image border.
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
from PIL import Image  # noqa: E402

from src.data import cache_path, get_transforms  # noqa: E402
from src.gradcam import explain  # noqa: E402
from src.models import load_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/convnext_base_full_f1_s0_k0.pt")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--n-errors", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.ckpt, device)
    classes, size, name = meta["class_names"], meta["image_size"], meta["model"]
    tf = get_transforms(size, train=False)

    test = pd.read_csv(args.splits)
    test = test[test["is_test"]].reset_index(drop=True)
    imgs = [Image.open(cache_path(args.cache_dir, p)).convert("RGB").resize((size, size), Image.BILINEAR)
            for p in test["path"]]
    X = torch.stack([tf(im) for im in imgs])
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), 25):
            probs.append(torch.softmax(model(X[i:i + 25].to(device)).float(), 1).cpu().numpy())
    probs = np.concatenate(probs)
    pred, conf, true = probs.argmax(1), probs.max(1), test["label"].to_numpy()
    print(f"test accuracy of this checkpoint: {(pred == true).mean():.3f}")

    def cam_for(i):
        rgb = np.asarray(imgs[i], dtype=np.float32) / 255.0
        _, overlay = explain(model, name, X[i:i + 1].to(device), rgb, target_class=int(pred[i]))
        return (rgb * 255).astype(np.uint8), overlay

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # figure 1: two most confident correct examples per class
    fig, axs = plt.subplots(len(classes), 4, figsize=(9, 2.3 * len(classes)))
    for r, c in enumerate(classes):
        idx = [i for i in np.argsort(-conf) if true[i] == r and pred[i] == r][:2]
        for k in range(2):
            for j in range(2):
                axs[r, 2 * k + j].axis("off")
            if k < len(idx):
                raw, ov = cam_for(idx[k])
                axs[r, 2 * k].imshow(raw)
                axs[r, 2 * k + 1].imshow(ov)
                axs[r, 2 * k].set_title(f"{c} ({conf[idx[k]]:.0%})", fontsize=8)
                axs[r, 2 * k + 1].set_title("Grad-CAM", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gradcam_correct.png", dpi=150)
    plt.close(fig)

    # figure 2: most confident mistakes
    wrong = [i for i in np.argsort(-conf) if pred[i] != true[i]][:args.n_errors]
    if wrong:
        ncols = 4
        nrows = int(np.ceil(len(wrong) / (ncols // 2)))
        fig, axs = plt.subplots(nrows, ncols, figsize=(9, 2.5 * nrows), squeeze=False)
        for a in axs.ravel():
            a.axis("off")
        for n, i in enumerate(wrong):
            r, k = divmod(n, ncols // 2)
            raw, ov = cam_for(i)
            axs[r, 2 * k].imshow(raw)
            axs[r, 2 * k + 1].imshow(ov)
            axs[r, 2 * k].set_title(f"true: {classes[true[i]]}", fontsize=7)
            axs[r, 2 * k + 1].set_title(f"pred: {classes[pred[i]]} ({conf[i]:.0%})", fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "gradcam_errors.png", dpi=150)
        plt.close(fig)
    print(f"Wrote {out / 'gradcam_correct.png'} and {out / 'gradcam_errors.png'}")


if __name__ == "__main__":
    main()