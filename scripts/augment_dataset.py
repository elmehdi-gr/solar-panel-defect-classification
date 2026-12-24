"""Offline, class-aware augmentation that balances the TRAINING set to >= --target-train per class.

Input: the 873 photos of data/splits.csv (test set + 5 folds).
Class balance comes from augmented copies alone. Design choices:
  * the copies of one photo cycle through the 7 non-identity dihedral moves (4 rotations x mirror)
    before any move repeats, so the up to 8 copies of a Physical-Damage photo are all oriented
    differently;
  * a copy is fully determined by (seed, photo, copy number): runs with different --target-train
    share the same files in data/augmented (only the split CSV differs), see run_target_sweep.ps1.

Run it AFTER make_splits.py. Why after: if augmented copies were made before the split, copies
of one photo would land in training and in validation/test, and the scores would be inflated
(the same leakage as near-duplicates). So:
  * only development images (is_test = False) are augmented, never test images;
  * each copy inherits the fold of its source photo, and src/data.py never puts a copy in the
    validation set: validation and test stay 100 % real photos;
  * for every fold k, training images of a class (real + copies) are >= --target-train.

Output
  data/augmented/<class>/<name>_<ext>__aug01.jpg ...   (256x256 JPEG, like the cache)
  data/splits_aug.csv   = data/splits.csv + one row per copy, with columns
                          is_aug (bool) and source (path of the real photo it comes from)
  results/augmentation_counts.csv, results/aug_preview_<class>.png
Point configs/base.yaml at it:  splits_csv: data/splits_aug.csv  and  aug_root: data/augmented

    python scripts/augment_dataset.py                  # target 500 training images per class
    python scripts/augment_dataset.py --target-train 800 --out-splits data/splits_aug_t800.csv --results results/sweep/t800
Rerunning is safe: copies that already exist are not regenerated (same seed = same images).

The per-class policies (POLICIES below) avoid transforms that could change the label:
  Clean          never lower contrast or add strong blur (a hazy clean panel looks Dusty)
  Electrical-dmg no hue shift, mild saturation (burn marks and discoloration ARE the signal)
  Physical-Dmg   little blur (thin cracks vanish), gentle crops (keep the crack in frame)
  Bird-drop      gentle crops (keep the droppings), little blur
  Snow-Covered   no hue shift (snow must stay white), limited brightening (no clipping)
  Dusty          moderate everything; blur allowed (helps the blur robustness we measured)
"""
import argparse
import math
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter, ImageOps  # noqa: E402
from tqdm import tqdm  # noqa: E402

# crop: min area kept by the random crop; rot: max small-angle rotation (deg)
# bright/contrast/sat: factor ranges; hue: max hue shift (fraction of the colour wheel)
# noise: (probability, max std on 0..1 scale); blur: (probability, max radius px at 256 px)
# sharpen: probability of a mild sharpening
POLICIES = {
    "Bird-drop":         dict(crop=0.80, rot=20, bright=(0.75, 1.25), contrast=(0.85, 1.25),
                              sat=(0.80, 1.20), hue=0.02, noise=(0.4, 0.03), blur=(0.10, 0.6), sharpen=0.3),
    "Clean":             dict(crop=0.70, rot=20, bright=(0.75, 1.25), contrast=(1.00, 1.25),
                              sat=(0.90, 1.30), hue=0.03, noise=(0.3, 0.025), blur=(0.15, 0.6), sharpen=0.2),
    "Dusty":             dict(crop=0.70, rot=20, bright=(0.75, 1.25), contrast=(0.85, 1.15),
                              sat=(0.80, 1.20), hue=0.02, noise=(0.4, 0.03), blur=(0.30, 1.2), sharpen=0.0),
    "Electrical-damage": dict(crop=0.85, rot=15, bright=(0.85, 1.15), contrast=(0.90, 1.15),
                              sat=(0.90, 1.10), hue=0.00, noise=(0.3, 0.02), blur=(0.10, 0.5), sharpen=0.3),
    "Physical-Damage":   dict(crop=0.80, rot=20, bright=(0.80, 1.20), contrast=(0.90, 1.25),
                              sat=(0.85, 1.15), hue=0.02, noise=(0.3, 0.02), blur=(0.10, 0.5), sharpen=0.4),
    "Snow-Covered":      dict(crop=0.75, rot=20, bright=(0.80, 1.15), contrast=(0.85, 1.20),
                              sat=(0.80, 1.10), hue=0.00, noise=(0.4, 0.03), blur=(0.30, 1.2), sharpen=0.0),
}
DEFAULT_POLICY = dict(crop=0.80, rot=15, bright=(0.8, 1.2), contrast=(0.9, 1.15), sat=(0.9, 1.1),
                      hue=0.0, noise=(0.3, 0.02), blur=(0.1, 0.6), sharpen=0.2)
_T = Image.Transpose
DIHEDRAL = [[], [_T.ROTATE_90], [_T.ROTATE_180], [_T.ROTATE_270], [_T.FLIP_LEFT_RIGHT],
            [_T.FLIP_TOP_BOTTOM], [_T.FLIP_LEFT_RIGHT, _T.ROTATE_90], [_T.FLIP_TOP_BOTTOM, _T.ROTATE_90]]


def load_source(path: Path, side: int = 512) -> Image.Image:
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", (side, side))
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((side, side), Image.Resampling.LANCZOS)
    return im


def copy_name(cname: str, path: str, copy: int) -> str:
    """Relative path of copy number `copy` of the real photo `path`.

    The extension is part of the name: the dataset has photos that differ only by extension
    (e.g. "Electrical (1).jpg" and "Electrical (1).png", two different photos). With the stem alone
    their copies would share one file name, and the second photo would silently reuse the copies
    of the first one."""
    p = Path(path)
    sub = p.relative_to(cname) if p.parts[0] == cname else p
    tag = "__".join(sub.with_suffix("").parts) + "_" + p.suffix.lstrip(".").lower()
    return f"{cname}/{tag}__aug{copy:02d}.jpg"


def dihedral_for(path: str, copy: int, seed: int) -> int:
    """Dihedral move of copy number `copy` (1, 2, ...) of `path`: a per-photo random order of the
    7 non-identity moves, so copies 1-7 are all differently oriented, then the order repeats."""
    order = np.random.default_rng((seed * 7_919 + zlib.crc32(path.encode())) % (2 ** 32)).permutation(7) + 1
    return int(order[(copy - 1) % 7])


def augment(im: Image.Image, pol: dict, rng: np.random.Generator, size: int, dihedral: int) -> Image.Image:
    # geometry: a dihedral move (always a different orientation from the original) ...
    for op in DIHEDRAL[dihedral]:
        im = im.transpose(op)
    # ... then a small rotation, cropped to the inscribed square so no black corners appear
    ang = float(rng.uniform(-pol["rot"], pol["rot"]))
    if abs(ang) > 1:
        w, h = im.size
        im = im.rotate(ang, resample=Image.Resampling.BICUBIC)
        a = math.radians(abs(ang))
        c, s_ = math.cos(a), math.sin(a)
        # largest centred rectangle with the same aspect ratio inside the rotated image
        k = min(w / (w * c + h * s_), h / (w * s_ + h * c)) * 0.99
        cw, ch = w * k, h * k
        im = im.crop(((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2))
    # random resized crop: keeps >= pol["crop"] of the area, aspect 3/4..4/3
    w, h = im.size
    area = w * h * rng.uniform(pol["crop"], 1.0)
    ar = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
    cw, ch = min(w, int(round(math.sqrt(area * ar)))), min(h, int(round(math.sqrt(area / ar))))
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((size, size), Image.Resampling.LANCZOS)

    # photometric, in random order
    ops = ["bright", "contrast", "sat", "hue"]
    for name in rng.permutation(ops):
        if name == "bright":
            im = ImageEnhance.Brightness(im).enhance(rng.uniform(*pol["bright"]))
        elif name == "contrast":
            im = ImageEnhance.Contrast(im).enhance(rng.uniform(*pol["contrast"]))
        elif name == "sat":
            im = ImageEnhance.Color(im).enhance(rng.uniform(*pol["sat"]))
        elif name == "hue" and pol["hue"] > 0:
            hsv = np.array(im.convert("HSV"), dtype=np.int16)
            hsv[..., 0] = (hsv[..., 0] + int(rng.uniform(-pol["hue"], pol["hue"]) * 255)) % 256
            im = Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")
    if rng.random() < pol["sharpen"]:
        im = ImageEnhance.Sharpness(im).enhance(rng.uniform(1.2, 1.8))
    if rng.random() < pol["blur"][0]:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, pol["blur"][1])))
    if rng.random() < pol["noise"][0]:
        a = np.asarray(im, dtype=np.float32) / 255
        a = a + rng.normal(0, rng.uniform(0.005, pol["noise"][1]), a.shape)
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return im


def plan_copies(dev: pd.DataFrame, folds: int, target: int) -> dict:
    """Greedy: number of copies per source path so every fold's training set has >= target.

    Training set of fold k = everything in the other folds. A copy of a photo in fold j counts
    for every k != j. Each step raises the worst fold, taking the source from the fold that
    currently has the most training images, and the least-copied photo in it.
    """
    copies = {p: 0 for p in dev["path"]}
    by_fold = {k: list(dev.loc[dev["fold"] == k, "path"]) for k in range(folds)}
    total = {k: len(by_fold[k]) for k in range(folds)}
    grand = sum(total.values())
    train = lambda k: grand - total[k]  # noqa: E731
    while min(train(k) for k in range(folds)) < target:
        worst = min(range(folds), key=train)
        cand = [j for j in range(folds) if j != worst and by_fold[j]]
        j = max(cand, key=train)
        p = min(by_fold[j], key=lambda q: copies[q])
        copies[p] += 1
        total[j] += 1
        grand += 1
    return copies


def preview(rows, aug_root: Path, raw_root: Path, cname: str, out: Path, n: int = 4):
    """One row per source photo: the real photo, then up to n of its copies."""
    srcs = list(dict.fromkeys(r["source"] for r in rows))[:4]
    if not srcs:
        return
    t = 160
    canvas = Image.new("RGB", ((n + 1) * (t + 6), len(srcs) * (t + 6)), "white")
    for i, s in enumerate(srcs):
        ims = [load_source(raw_root / s, 400).resize((t, t))]
        ims += [Image.open(aug_root / r["path"]).resize((t, t)) for r in rows if r["source"] == s][:n]
        for j, im in enumerate(ims):
            canvas.paste(im, (j * (t + 6), i * (t + 6)))
    out.mkdir(parents=True, exist_ok=True)
    canvas.save(out / f"aug_preview_{cname}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--data-root", default="data/raw")
    ap.add_argument("--aug-root", default="data/augmented")
    ap.add_argument("--out-splits", default="data/splits_aug.csv")
    ap.add_argument("--target-train", type=int, default=500,
                    help="minimum training images per class in EVERY fold (real + copies)")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    df = pd.read_csv(args.splits)
    if "is_aug" in df and df["is_aug"].astype(bool).any():
        raise SystemExit(f"{args.splits} already contains augmented copies: pass the split of real photos")
    df["is_aug"] = False
    df["source"] = df["path"]
    folds = int(df.loc[~df["is_test"], "fold"].max()) + 1
    aug_root, raw_root = Path(args.aug_root), Path(args.data_root)

    new_rows, count_rows = [], []
    for cname, g in df[~df["is_test"]].groupby("class_name"):
        pol = POLICIES.get(cname, DEFAULT_POLICY)
        if cname not in POLICIES:
            print(f"[warn] no policy for class '{cname}', using the default one")
        copies = plan_copies(g, folds, args.target_train)
        cls_rows = []
        for _, src in tqdm(g.iterrows(), total=len(g), desc=f"augmenting {cname}"):
            n = copies[src["path"]]
            if n == 0:
                continue
            img = None
            for c in range(1, n + 1):
                rel = copy_name(cname, src["path"], c)
                dst = aug_root / rel
                if not dst.exists():
                    if img is None:
                        img = load_source(raw_root / src["path"])
                    seed = (args.seed * 1_000_003 + zlib.crc32(src["path"].encode()) + c) % (2 ** 32)
                    out = augment(img, pol, np.random.default_rng(seed), args.size,
                                  dihedral_for(src["path"], c, args.seed))
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    out.save(dst, "JPEG", quality=95)
                row = {**src.to_dict(), "path": rel, "is_aug": True, "source": src["path"]}
                if "orig_test" in df:
                    row["orig_test"] = False
                cls_rows.append(row)
        new_rows += cls_rows
        preview(cls_rows, aug_root, raw_root, cname, Path(args.results))

        aug_fold = pd.Series([r["fold"] for r in cls_rows], dtype=int).value_counts()
        real_fold = g["fold"].value_counts()
        for k in range(folds):
            real_tr = int(real_fold.drop(k, errors="ignore").sum())
            aug_tr = int(aug_fold.drop(k, errors="ignore").sum())
            count_rows.append({"class_name": cname, "fold": k, "train_real": real_tr,
                               "train_aug": aug_tr, "train_total": real_tr + aug_tr,
                               "val_real": int(real_fold.get(k, 0))})

    out = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    dup = out.loc[out["is_aug"], "path"].duplicated()
    if dup.any():
        raise SystemExit(f"{int(dup.sum())} copies share a file name (e.g. {out.loc[out['is_aug'], 'path'][dup].iloc[0]})")
    Path(args.out_splits).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_splits, index=False)

    counts = pd.DataFrame(count_rows)
    Path(args.results).mkdir(parents=True, exist_ok=True)
    counts.to_csv(Path(args.results) / "augmentation_counts.csv", index=False)
    table = counts.pivot_table(index="class_name", columns="fold", values="train_total")
    table.columns = [f"train_k{k}" for k in table.columns]
    table.insert(0, "real_dev", df[~df["is_test"]].groupby("class_name").size())
    table.insert(1, "copies", pd.DataFrame(new_rows).groupby("class_name").size() if new_rows else 0)
    table["test_real"] = df[df["is_test"]].groupby("class_name").size()
    print("\nTraining images per class and fold (real + copies); validation and test are real only:")
    print(table.fillna(0).astype(int).to_string())
    print(f"\nWrote {len(new_rows)} copies to {aug_root}, splits to {args.out_splits}, "
          f"previews to {args.results}\\aug_preview_<class>.png")


if __name__ == "__main__":
    main()
