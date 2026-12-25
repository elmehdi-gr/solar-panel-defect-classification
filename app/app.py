"""Demo app: upload a solar panel photo -> predicted condition + Grad-CAM heatmap, and a check that
tells whether the photo is already in the dataset.

Run from the repository root (.venv active):
    python app/app.py

Default model: ConvNeXt-Base, full fine-tuning, fold 0 (5-fold mean test macro-F1
0.919 +- 0.008; this checkpoint scores 0.920 accuracy on the 125 test images).
Use another checkpoint with:  $env:PV_CHECKPOINT="checkpoints/<run_id>.pt"

Duplicate check: every upload is compared with the dataset photos (data/splits.csv, data/raw) using
a perceptual hash that survives resizing, re-saving, 90-degree rotations and mirroring. If the photo
is already in the dataset, the app says whether the model was trained on it (not a fair test) or it
is a test image (a fair test). The first start indexes the photos (~1 min), then the index is cached.
The cached index is enough afterwards. With neither the photos nor the index, the app still predicts
and says that the check is off.

The same file runs on Hugging Face Spaces (ZeroGPU), where a GPU is only lent during
run_on_gpu(). When none is available (daily quota used up), the app runs on the CPU instead.
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import spaces  # noqa: E402  (Hugging Face Spaces only; must be imported before torch)
    gpu, ON_SPACES = spaces.GPU(duration=15), True
except ImportError:  # any other computer
    ON_SPACES = False

    def gpu(fn):
        return fn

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
model, meta = load_checkpoint(CKPT, "cpu")
model.to(device)
cpu_model = load_checkpoint(CKPT, "cpu")[0] if ON_SPACES else None  # used when no GPU is lent
CLASSES, SIZE, NAME = meta["class_names"], meta["image_size"], meta["model"]
transform = get_transforms(SIZE, train=False)
print(f"Loaded {NAME} ({meta['strategy']}) from {CKPT} on {device}")

# fold the checkpoint was trained for (run ids end in _k<fold>): its validation fold is not trained on
_fold = re.search(r"_k(\d+)\.pt$", CKPT)
try:
    index = DatasetIndex(ckpt_fold=int(_fold.group(1)) if _fold else 0)
    print(f"Duplicate check ready: {int(index.valid.sum())} of {len(index.df)} dataset photos indexed")
except Exception as e:  # the app still works without the dataset, just without the check
    index = None
    print(f"WARNING: duplicate check off ({type(e).__name__}: {e})")


def duplicate_note(img, predicted: str) -> str:
    """What the duplicate check found, always shown so that a missing check is never silent."""
    if index is None:
        return ("⚠️ **Duplicate check off:** the dataset photos are not available, so the app cannot "
                "tell whether this photo was used for training.")
    missing = len(index.df) - int(index.valid.sum())
    partial = (f" ({missing} of the {len(index.df)} dataset photos are missing from `data/raw` and were "
               "not compared.)") if missing else ""
    return (describe(index.lookup(img), predicted) or "✅ This photo was not found in the dataset.") + partial


def prepare(img: Image.Image):
    """Same preprocessing as training: EXIF fix, RGB, 256x256 squash, then 224 + normalization."""
    img = ImageOps.exif_transpose(img).convert("RGB").resize((256, 256), Image.LANCZOS)
    x = transform(img).unsqueeze(0)
    rgb = np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return x, rgb


def run_model(net, dev, x, rgb):
    """Class probabilities and Grad-CAM overlay of the predicted class, as numpy arrays."""
    x = x.to(dev)
    with torch.no_grad():
        probs = torch.softmax(net(x).float(), dim=1)[0].cpu().numpy()
    try:
        _, overlay = explain(net, NAME, x, rgb, target_class=int(probs.argmax()))
        cam_note = ""
    except Exception as e:  # never let a heatmap problem hide the prediction
        overlay = (rgb * 255).astype(np.uint8)
        cam_note = f"\n\n(Heatmap unavailable: {type(e).__name__})"
    return probs, overlay, cam_note


@gpu
def run_on_gpu(x, rgb):
    return run_model(model, device, x, rgb)


def run(x, rgb):
    try:
        return run_on_gpu(x, rgb)
    except Exception as e:  # on Spaces: GPU quota used up, or GPU worker error
        if cpu_model is None:
            raise
        print(f"No GPU ({type(e).__name__}: {e}), running on the CPU")
        return run_model(cpu_model, torch.device("cpu"), x, rgb)


def predict(img):
    if img is None:
        return None, None, "Upload a photo first."
    probs, overlay, cam_note = run(*prepare(img))
    top = int(probs.argmax())

    msg = f"**Prediction: {CLASSES[top]}** ({probs[top]:.0%} confidence)"
    if probs[top] < LOW_CONF:
        msg += ("\n\n⚠️ Low confidence. The photo may be unclear, or show something "
                "outside the 6 classes the model knows.")
    msg = duplicate_note(img, CLASSES[top]) + "\n\n" + msg + cam_note
    return {c: float(p) for c, p in zip(CLASSES, probs)}, overlay, msg


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Solar panel photo"),
    outputs=[
        gr.Label(num_top_classes=3, label="Top 3 classes"),
        gr.Image(label="Grad-CAM: where the model looked"),
        gr.Markdown(),
    ],
    title="Solar panel condition classifier",
    description=("Classes: " + ", ".join(CLASSES) + ". "
                 "Trained on a public solar-panel dataset "
                 "(873 photos), so results on very different cameras or lighting may be "
                 "less reliable. Blurry photos are the main weakness; rotation, brightness and "
                 "mild noise have little effect."),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
