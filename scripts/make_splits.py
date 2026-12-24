"""Build data/splits.csv: stratified, near-duplicate-safe test split + K development folds.

Layout expected: <data-root>/<class_name>/**/*.jpg  (one folder per class, merged, not pre-split).

Leakage control
---------------
Images are grouped into clusters before splitting:
  * exact duplicates (same MD5), and
  * near-duplicates (perceptual hash Hamming distance <= --phash-threshold), which catches
    resized, re-encoded or slightly cropped copies of the same photo.
A whole cluster always lands in the same split (test or one development fold), so a
near-copy of a training image can never appear in validation or test.

Output columns: path, class_name, label, md5, group, is_test, fold
(`group` is new; every downstream consumer that only reads the old columns keeps working.)
Side outputs: results/dataset_summary.csv, results/near_duplicates.csv
"""
import argparse
import hashlib
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash_of(path: Path) -> np.ndarray:
    """64-bit perceptual hash as a boolean vector. JPEG draft mode speeds up huge images."""
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("RGB", (512, 512))
        im = ImageOps.exif_transpose(im).convert("RGB")
        return imagehash.phash(im).hash.flatten()


def cluster_groups(hashes: np.ndarray, md5s: pd.Series, threshold: int):
    """Union-find over (near-)duplicate pairs. Returns (group ids, pair list)."""
    n = len(hashes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    dist = (hashes[:, None, :] != hashes[None, :, :]).sum(-1)
    pairs = [(int(i), int(j), int(dist[i, j]))
             for i, j in np.argwhere(np.triu(dist <= threshold, k=1))]
    for i, j, _ in pairs:
        union(i, j)

    first_by_md5 = {}
    for i, m in enumerate(md5s):
        if m in first_by_md5:
            union(first_by_md5[m], i)
        else:
            first_by_md5[m] = i

    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots]), pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/raw")
    ap.add_argument("--out", default="data/splits.csv")
    ap.add_argument("--summary-out", default="results/dataset_summary.csv")
    ap.add_argument("--dups-out", default="results/near_duplicates.csv")
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--phash-threshold", type=int, default=4,
                    help="max Hamming distance (of 64 bits) for two images to be near-duplicates")
    args = ap.parse_args()

    root = Path(args.data_root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if not classes:
        raise SystemExit(f"No class folders found in {root}")

    rows, hashes = [], []
    files = [(label, cname, p) for label, cname in enumerate(classes)
             for p in sorted((root / cname).rglob("*")) if p.suffix.lower() in IMG_EXT]
    for label, cname, p in tqdm(files, desc="hashing images"):
        rows.append({"path": p.relative_to(root).as_posix(), "class_name": cname,
                     "label": label, "md5": md5_of(p)})
        hashes.append(phash_of(p))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No images found.")

    n_exact = len(df) - df["md5"].nunique()
    groups, pairs = cluster_groups(np.array(hashes), df["md5"], args.phash_threshold)
    df["group"] = groups

    sizes = df.groupby("group").size()
    cross = [(i, j, d) for i, j, d in pairs if df.label[i] != df.label[j]]
    print(f"{len(df)} images, {len(classes)} classes")
    print(f"{n_exact} exact-duplicate files, {len(pairs)} near-duplicate pairs "
          f"(pHash distance <= {args.phash_threshold})")
    print(f"{int((sizes > 1).sum())} clusters with >1 image, largest cluster = {int(sizes.max())} images")
    print(f"{len(cross)} near-duplicate pair(s) across DIFFERENT classes:")
    for i, j, d in cross:
        print(f"   d={d}: {df.path[i]}  <->  {df.path[j]}   (check for a labeling error)")

    dup_rows = [{"path_a": df.path[i], "class_a": df.class_name[i],
                 "path_b": df.path[j], "class_b": df.class_name[j], "phash_distance": d}
                for i, j, d in pairs]
    dp = Path(args.dups_out)
    dp.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dup_rows).to_csv(dp, index=False)

    # 1) held-out test set: one group-aware, stratified fold out of ~1/test_size
    n_test_splits = max(2, round(1 / args.test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=args.seed)
    _, test_idx = next(sgkf.split(df, df["label"], df["group"]))
    df["is_test"] = False
    df.loc[df.index[test_idx], "is_test"] = True

    # 2) K development folds on the rest
    df["fold"] = -1
    dev = df[~df["is_test"]]
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for k, (_, val_idx) in enumerate(sgkf.split(dev, dev["label"], dev["group"])):
        df.loc[dev.index[val_idx], "fold"] = k

    # sanity checks: no cluster and no md5 spans two splits
    df["split"] = np.where(df["is_test"], "test", "fold" + df["fold"].astype(str))
    assert df.groupby("group")["split"].nunique().max() == 1, "a duplicate cluster spans two splits"
    assert df.groupby("md5")["split"].nunique().max() == 1, "an exact duplicate spans two splits"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="split")[["path", "class_name", "label", "md5", "group", "is_test", "fold"]] \
      .to_csv(out, index=False)

    # per-class counts, handy for the dataset table in the paper
    summary = df.pivot_table(index="class_name", columns="split", values="path",
                             aggfunc="count", fill_value=0)
    summary["total"] = summary.sum(axis=1)
    sp = Path(args.summary_out)
    sp.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(sp)
    print("\n" + summary.to_string())
    print(f"\nWrote {out}, {sp} and {dp}")


if __name__ == "__main__":
    main()