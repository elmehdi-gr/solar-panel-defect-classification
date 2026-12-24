"""Is an uploaded photo already in the dataset? Used by app/app.py.

Every photo listed in data/splits.csv gets a perceptual hash of its 8 rotated / mirrored variants
(src/imghash.py), so a re-saved, resized, rotated or mirrored copy of a dataset photo is found too.
The hashes are computed once and cached in data/cache/app_hash_index.npz. The cache is rebuilt when
splits.csv changes, and is only kept when every photo was found in data/raw.

What a match means for the model in the app (trained on fold `ckpt_fold`):
  test        never used for training or model selection -> a fair test
  validation  not trained on, but used for early stopping -> nearly fair
  train       the model learned from this photo -> NOT a fair test
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.imghash import _popcount, dihedral_hashes, open_small

DUPLICATE_MAX = 4   # same threshold as make_splits.py: the same photo, possibly re-saved/rotated/mirrored
SIMILAR_MAX = 8     # 5..8: probably an edited (cropped, recoloured) version; worth a warning


@dataclass
class Match:
    path: str
    class_name: str
    role: str        # "train", "validation" or "test" for the loaded checkpoint
    distance: int    # pHash Hamming distance out of 64 (0 = identical content)


class DatasetIndex:
    def __init__(self, splits_csv="data/splits.csv", data_root="data/raw",
                 cache="data/cache/app_hash_index.npz", ckpt_fold=0, log=print):
        self.ckpt_fold = ckpt_fold
        splits_csv, data_root, cache = Path(splits_csv), Path(data_root), Path(cache)
        df = pd.read_csv(splits_csv)
        key = hashlib.md5(splits_csv.read_bytes()).hexdigest()

        hashes = None
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            # an all-zero row is a photo that was missing when the index was made: build it again
            if str(z["key"]) == key and len(z["hashes"]) == len(df) and z["hashes"].any(axis=1).all():
                hashes = z["hashes"]
        if hashes is None:
            if not any((data_root / rel).exists() for rel in df["path"]):
                raise FileNotFoundError(f"no dataset photo found in {data_root}")
            log(f"Indexing {len(df)} dataset photos for the duplicate check (once, ~1 min)...")
            hashes = np.zeros((len(df), 8), dtype=np.uint64)
            for i, rel in enumerate(df["path"]):
                p = data_root / rel
                if p.exists():   # a missing file keeps an all-zero hash, which never matches
                    hashes[i] = dihedral_hashes(open_small(p))
            if hashes.any(axis=1).all():
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, key=key, hashes=hashes)
        self.df, self.hashes = df.reset_index(drop=True), hashes
        self.valid = hashes.any(axis=1)

    def _role(self, row) -> str:
        if bool(row["is_test"]):
            return "test"
        return "validation" if int(row["fold"]) == self.ckpt_fold else "train"

    def lookup(self, img: Image.Image, max_distance=SIMILAR_MAX):
        """Dataset photos within `max_distance` of `img`, closest first."""
        q = dihedral_hashes(ImageOps.exif_transpose(img).convert("RGB"))
        # min over variants in both directions, exactly as distance_matrix() in imghash.py
        d1 = _popcount(np.bitwise_xor(q[0], self.hashes)).min(axis=1)
        d2 = _popcount(np.bitwise_xor(q[:, None], self.hashes[:, 0][None, :])).min(axis=0)
        d = np.minimum(d1, d2)
        d[~self.valid] = 64
        idx = np.where(d <= max_distance)[0]
        idx = idx[np.argsort(d[idx], kind="stable")]
        return [Match(self.df.at[i, "path"], self.df.at[i, "class_name"],
                      self._role(self.df.loc[i]), int(d[i])) for i in idx]


_SEVERITY = {"train": 0, "validation": 1, "test": 2}


def describe(matches, predicted: str) -> str:
    """Markdown warning for the app; empty string when the photo is new."""
    if not matches:
        return ""
    dups = [m for m in matches if m.distance <= DUPLICATE_MAX]
    if dups:
        # several dataset photos can be copies of each other: report the most problematic one
        m = min(dups, key=lambda x: (_SEVERITY[x.role], x.distance))
        kind = "the same as" if m.distance == 0 else "a near-copy of"
        verdict = "correct" if predicted == m.class_name else "wrong"
        head = (f"This photo is {kind} a dataset photo, even if re-saved, resized, rotated or mirrored: "
                f"`{m.path}` (label **{m.class_name}**).")
        if m.role == "train":
            return (f"⚠️ **Already in the dataset: not a fair test.** {head} "
                    f"The model was trained on it, so the prediction ({verdict}) says little about "
                    f"how it does on new photos. "
                    f"Use a photo that is not in the dataset.")
        if m.role == "validation":
            return (f"ℹ️ **Already in the dataset (validation image).** {head} The model was not trained "
                    f"on it but it was used for early stopping. Prediction is {verdict}.")
        return (f"ℹ️ **Already in the dataset (test image).** {head} The model never saw it during "
                f"training, so this is a fair test. Prediction is {verdict}.")
    m = matches[0]
    note = " It was used for training." if m.role == "train" else ""
    return (f"ℹ️ Looks similar to the dataset photo `{m.path}` (label {m.class_name}, distance "
            f"{m.distance}/64). If it is an edited or cropped version of it, the result is not a fair "
            f"test.{note}")
