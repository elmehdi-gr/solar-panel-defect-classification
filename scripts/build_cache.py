"""Resize every image listed in data/splits.csv once and store it under data/cache/.

Usage (from the project root):  python scripts/build_cache.py
Then set `cache_dir: data/cache` in configs/base.yaml.
With augmented copies:  python scripts/build_cache.py --splits data/splits_aug.csv
(copies are read from --aug-root and cached under data/cache/_aug/).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.data import build_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--data-root", default="data/raw")
    ap.add_argument("--aug-root", default="data/augmented")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.splits)
    n = build_cache(df, args.data_root, args.cache_dir, args.size, overwrite=args.overwrite,
                    aug_root=args.aug_root)
    print(f"Cached {n} new images ({len(df)} total) in {args.cache_dir} at {args.size}x{args.size}")


if __name__ == "__main__":
    main()