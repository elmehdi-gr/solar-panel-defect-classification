"""Web app: upload a solar panel photo -> predicted condition + Grad-CAM heatmap.

Run from the project root (.venv active):
    pip install gradio
    python app/app.py

Default model: ConvNeXt-Base, full fine-tuning, fold 0 (5-fold mean test macro-F1
0.919 +- 0.008; this checkpoint scores 0.920 accuracy on the 125 test images).
Use another checkpoint with:  $env:PV_CHECKPOINT="checkpoints/<run_id>.pt"
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from src.data import get_transforms  # noqa: E402
from src.gradcam import explain  # noqa: E402
from src.models import load_checkpoint  # noqa: E402

CKPT = os.environ.get("PV_CHECKPOINT", "checkpoints/convnext_base_full_f1_s0_k0.pt")
LOW_CONF = 0.60  # below this top probability the app warns the user

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, meta = load_checkpoint(CKPT, device)
CLASSES, SIZE, NAME = meta["class_names"], meta["image_size"], meta["model"]
transform = get_transforms(SIZE, train=False)
print(f"Loaded {NAME} ({meta['strategy']}) from {CKPT} on {device}")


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
