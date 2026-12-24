"""TEST VERSION of app/app.py with a duplicate check: the same app, plus a warning when the
uploaded photo is already in the dataset. app/app.py itself does not have the check.

Run from the project root (.venv active):
    pip install gradio
    python app/app_dupcheck.py

Default model: ConvNeXt-Base, full fine-tuning, fold 0 (5-fold mean test macro-F1
0.919 +- 0.008; this checkpoint scores 0.920 accuracy on the 125 test images).
Use another checkpoint with:  $env:PV_CHECKPOINT="checkpoints/<run_id>.pt"

Duplicate check: every upload is compared with the dataset photos (data/splits.csv, data/raw)
using the same rotation/mirror-aware perceptual hash as make_splits.py. If the photo is already
in the dataset the app says so, and whether the model was trained on it (not a fair test) or it
is a test image (a fair test). The first start indexes the dataset once (~1 min), then it is cached.
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from src.data import get_transforms  # noqa: E402
from src.dataset_lookup import DatasetIndex, describe  # noqa: E402
from src.gradcam import explain  # noqa: E402
from src.models import load_checkpoint  # noqa: E402

CKPT = os.environ.get("PV_CHECKPOINT", "checkpoints/convnext_base_full_f1_s0_k0.pt")
LOW_CONF = 0.60  # below this top probability the app warns the user

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, meta = load_checkpoint(CKPT, device)
CLASSES, SIZE, NAME = meta["class_names"], meta["image_size"], meta["model"]
transform = get_transforms(SIZE, train=False)
print(f"Loaded {NAME} ({meta['strategy']}) from {CKPT} on {device}")

# fold the checkpoint was trained for (run ids end in _k<fold>): its validation fold is not trained on
_fold = re.search(r"_k(\d+)\.pt$", CKPT)
try:
    index = DatasetIndex(ckpt_fold=int(_fold.group(1)) if _fold else 0)
    print(f"Duplicate check ready: {len(index.df)} dataset photos indexed")
except Exception as e:  # the app still works without the dataset, just without the check
    index = None
    print(f"Duplicate check disabled ({type(e).__name__}: {e})")


def prepare(img: Image.Image):
    """Same preprocessing as training: EXIF fix, RGB, 256x256 squash, then 224 + normalization."""
    img = ImageOps.exif_transpose(img).convert("RGB").resize((256, 256), Image.LANCZOS)
    x = transform(img).unsqueeze(0).to(device)
    rgb = np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return x, rgb


def predict(img):
    if img is None:
        return None, None, "Upload a photo first."
    x, rgb = prepare(img)
    with torch.no_grad():
        probs = torch.softmax(model(x).float(), dim=1)[0].cpu().numpy()
    top = int(probs.argmax())
    try:
        _, overlay = explain(model, NAME, x, rgb, target_class=top)
        cam_note = ""
    except Exception as e:  # never let a heatmap problem hide the prediction
        overlay = (rgb * 255).astype(np.uint8)
        cam_note = f"\n\n(Heatmap unavailable: {type(e).__name__})"

    msg = f"**Prediction: {CLASSES[top]}** ({probs[top]:.0%} confidence)"
    if index is not None:
        seen = describe(index.lookup(img), CLASSES[top])
        if seen:
            msg = seen + "\n\n" + msg
    if probs[top] < LOW_CONF:
        msg += ("\n\n⚠️ Low confidence. The photo may be unclear, or show something "
                "outside the 6 classes the model knows.")
    msg += cam_note
    return {c: float(p) for c, p in zip(CLASSES, probs)}, overlay, msg


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Solar panel photo"),
    outputs=[
        gr.Label(num_top_classes=3, label="Top 3 classes"),
        gr.Image(label="Grad-CAM: where the model looked"),
        gr.Markdown(),
    ],
    title="Solar panel condition classifier (duplicate-check test)",
    description=("Classes: " + ", ".join(CLASSES) + ". "
                 "Trained on a public solar-panel dataset "
                 "(873 photos), so results on very different cameras or lighting may be "
                 "less reliable. Blurry photos are the main weakness; rotation, brightness and "
                 "mild noise have little effect."),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
