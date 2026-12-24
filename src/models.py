"""Model registry, transfer strategies, and checkpoint loading (also used by the app)."""
import torch
import torch.nn as nn

# our name -> timm name
TIMM_NAMES = {
    "resnext101": "resnext101_32x8d",
    "densenet201": "densenet201",
    "swin_base": "swin_base_patch4_window7_224",
    "convnext_base": "convnext_base",  # stand-in for InternImage (see README)
}
TRANSFORMER_MODELS = {"swin_base"}
STRATEGIES = ("extract", "partial", "full")


class ScratchCNN(nn.Module):
    """Small 4-block CNN trained from scratch: the no-transfer baseline."""

    def __init__(self, num_classes: int, widths=(32, 64, 128, 256)):
        super().__init__()
        blocks, c_in = [], 3
        for c in widths:
            blocks += [
                nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(c_in, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

    def get_classifier(self):
        return self.classifier


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "scratch_cnn":
        return ScratchCNN(num_classes)
    if name == "internimage":
        raise NotImplementedError(
            "InternImage needs custom CUDA ops and is not in timm. Either wire in the official "
            "implementation here, or use `convnext_base` as a stand-in and say so in the paper.")
    if name not in TIMM_NAMES:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(TIMM_NAMES) + ['scratch_cnn']}")
    import timm
    return timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=num_classes)


def head_parameters(model: nn.Module):
    return list(model.get_classifier().parameters())


def set_strategy(model: nn.Module, model_name: str, strategy: str, partial_fraction: float = 0.3):
    """Freeze/unfreeze parameters according to the transfer strategy.

    extract: only the classification head trains.
    partial: head + the last `partial_fraction` of parameter tensors (in definition order,
             which follows depth for all our architectures).
    full:    everything trains. scratch_cnn is always full.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if model_name == "scratch_cnn" or strategy == "full":
        for p in model.parameters():
            p.requires_grad = True
        return
    for p in model.parameters():
        p.requires_grad = False
    for p in head_parameters(model):
        p.requires_grad = True
    if strategy == "partial":
        params = list(model.parameters())
        n_unfrozen = max(1, int(len(params) * partial_fraction))
        for p in params[-n_unfrozen:]:
            p.requires_grad = True


def apply_train_mode(model: nn.Module, strategy: str):
    """Call instead of model.train(). Keeps frozen BatchNorm/dropout in eval mode so that
    feature extraction really uses fixed pretrained features."""
    if strategy == "extract":
        model.eval()
        model.get_classifier().train()
        return
    model.train()
    if strategy == "partial":
        for m in model.modules():
            if not list(m.children()):
                ps = list(m.parameters())
                if ps and not any(p.requires_grad for p in ps):
                    m.eval()


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_checkpoint(path: str, device="cpu"):
    """Rebuild a model from a checkpoint written by src/train.py. Returns (model, meta)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    meta = {k: ckpt[k] for k in ("model", "strategy", "class_names", "image_size")}
    return model, meta
