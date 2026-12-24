"""Reusable Grad-CAM. Used by the paper figures AND the app, so write it once, here.

    from src.gradcam import explain
    cam, overlay = explain(model, "swin_base", input_tensor, rgb_float_image)

`input_tensor`: (1, 3, H, W) normalized tensor (see src.data.get_transforms(train=False)).
`rgb_float_image`: (H, W, 3) float array in [0, 1], same size, used for the overlay.

Requires `pip install grad-cam`. Check the target layer and the Swin reshape visually on a few
images before trusting the figures (heatmaps should light up on cracks, not on the border).
"""
import numpy as np
from src.models import TRANSFORMER_MODELS


def get_target_layers(model, model_name: str):
    """Last spatial feature layer for each architecture."""
    if model_name == "resnext101":
        return [model.layer4[-1]]
    if model_name == "densenet201":
        return [model.features.norm5]
    if model_name == "convnext_base":
        return [model.stages[-1]]
    if model_name == "swin_base":
        return [model.layers[-1].blocks[-1].norm1]
    if model_name == "scratch_cnn":
        return [model.features[-2]]  # last ReLU, just before the final max-pool
    raise ValueError(f"No Grad-CAM target layer defined for '{model_name}'")


def reshape_transform(tensor):
    """Turn transformer activations into (B, C, H, W) feature maps.

    - (B, N, C) token sequence -> square grid
    - (B, H, W, C) channels-last (timm Swin) -> channels-first
    """
    if tensor.dim() == 3:
        b, n, c = tensor.shape
        side = int(n ** 0.5)
        return tensor[:, -side * side:, :].reshape(b, side, side, c).permute(0, 3, 1, 2)
    if tensor.dim() == 4 and tensor.shape[1] == tensor.shape[2] and tensor.shape[3] != tensor.shape[1]:
        return tensor.permute(0, 3, 1, 2)
    return tensor


def explain(model, model_name: str, input_tensor, rgb_image: np.ndarray, target_class=None):
    """Return (cam, overlay): cam is (H, W) in [0, 1]; overlay is an (H, W, 3) uint8 image.

    target_class=None explains the predicted class.
    """
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    model.eval()
    transform = reshape_transform if model_name in TRANSFORMER_MODELS else None
    targets = None if target_class is None else [ClassifierOutputTarget(int(target_class))]
    with GradCAM(model=model, target_layers=get_target_layers(model, model_name),
                 reshape_transform=transform) as cam_algo:
        cam = cam_algo(input_tensor=input_tensor, targets=targets)[0]
    return cam, show_cam_on_image(rgb_image.astype(np.float32), cam, use_rgb=True)
