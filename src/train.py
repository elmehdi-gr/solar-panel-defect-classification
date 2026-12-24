"""One run = one experiment config -> checkpoint + metrics.json + preds.npz.

    python -m src.train --config configs/experiments/main_swin_base_partial_k0.yaml
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.data import build_loaders
from src.metrics import compute_metrics
from src.models import (apply_train_mode, build_model, count_params, head_parameters,
                        set_strategy)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cfg(exp_path: str, base_path: str) -> dict:
    cfg = yaml.safe_load(open(base_path))
    cfg.update(yaml.safe_load(open(exp_path)))
    return cfg


def make_run_id(cfg: dict) -> str:
    return f"{cfg['model']}_{cfg['strategy']}_f{cfg['fraction']:g}_s{cfg['seed']}_k{cfg['fold']}"


@torch.no_grad()
def predict(model, loader, device, criterion):
    """Return (mean loss, y_true, softmax probabilities) over a loader."""
    model.eval()
    losses, ys, ps = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(criterion(logits, y).item() * len(y))
        ys.append(y.cpu().numpy())
        ps.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    y_true, y_prob = np.concatenate(ys), np.concatenate(ps)
    return sum(losses) / len(y_true), y_true, y_prob


def build_optimizer(model, cfg):
    head_ids = {id(p) for p in head_parameters(model)}
    scratch = cfg["model"] == "scratch_cnn"
    head = [p for p in model.parameters() if p.requires_grad and (scratch or id(p) in head_ids)]
    body = [p for p in model.parameters() if p.requires_grad and not scratch and id(p) not in head_ids]
    groups = [{"params": head, "lr": cfg["lr_head"]}]
    if body:
        groups.append({"params": body, "lr": cfg["lr_backbone"]})
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", default="configs/base.yaml")
    ap.add_argument("--overwrite", action="store_true", help="rerun even if metrics.json exists")
    args = ap.parse_args()

    cfg = load_cfg(args.config, args.base)
    run_id = make_run_id(cfg)
    run_dir = Path(cfg["results_dir"]) / run_id
    if (run_dir / "metrics.json").exists() and not args.overwrite:
        print(f"[skip] {run_id} already done (use --overwrite to rerun)")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, class_names, sizes, train_frame = build_loaders(cfg)
    print(f"[{run_id}] device={device} sizes={sizes} classes={class_names}")

    pretrained = cfg["model"] != "scratch_cnn"
    model = build_model(cfg["model"], len(class_names), pretrained=pretrained).to(device)
    set_strategy(model, cfg["model"], cfg["strategy"], cfg["partial_unfreeze_fraction"])
    n_total, n_trainable = count_params(model)
    print(f"params: {n_total:,} total, {n_trainable:,} trainable")

    weight = None
    if cfg.get("class_weights"):
        counts = train_frame["label"].value_counts().sort_index().values
        weight = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss, best_epoch, best_state, bad = float("inf"), -1, None, 0
    t0 = time.time()

    for epoch in range(cfg["epochs"]):
        apply_train_mode(model, cfg["strategy"] if cfg["model"] != "scratch_cnn" else "full")
        tot_loss, correct, n = 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tot_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        scheduler.step()

        val_loss, yv, pv = predict(model, loaders["val"], device, criterion)
        val_acc = float((pv.argmax(1) == yv).mean())
        hist["train_loss"].append(tot_loss / n)
        hist["train_acc"].append(correct / n)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        print(f"epoch {epoch + 1:02d}/{cfg['epochs']}  train_loss={tot_loss / n:.4f} "
              f"train_acc={correct / n:.4f}  val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_loss < best_loss:
            best_loss, best_epoch, bad = val_loss, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"early stopping at epoch {epoch + 1}")
                break
    train_time = time.time() - t0

    # restore the best-validation weights, then evaluate val and test once
    model.load_state_dict(best_state)
    val_loss, yv, pv = predict(model, loaders["val"], device, criterion)
    test_loss, yt, pt = predict(model, loaders["test"], device, criterion)
    val_m = {"loss": val_loss, **compute_metrics(yv, pv)}
    test_m = {"loss": test_loss, **compute_metrics(yt, pt)}
    print(f"TEST acc={test_m['accuracy']:.4f} f1={test_m['f1_macro']:.4f} auc={test_m['auc_macro']}")

    torch.save({
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "model": cfg["model"], "strategy": cfg["strategy"],
        "class_names": class_names, "image_size": cfg["image_size"], "cfg": cfg,
    }, Path(cfg["checkpoint_dir"]) / f"{run_id}.pt")
    np.savez_compressed(run_dir / "preds.npz", y_true=yt, y_prob=pt)

    metrics = {
        "run_id": run_id, "model": cfg["model"], "strategy": cfg["strategy"],
        "fraction": cfg["fraction"], "seed": cfg["seed"], "fold": cfg["fold"],
        "n_train": sizes["train"], "n_val": sizes["val"], "n_test": sizes["test"],
        "class_names": class_names,
        "params_total": n_total, "params_trainable": n_trainable,
        "train_time_s": round(train_time, 1),
        "epochs_run": len(hist["train_loss"]), "best_epoch": best_epoch,
        "history": hist, "val": val_m, "test": test_m, "config": cfg,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
