"""Data loading. Everyone loads data ONLY through this module so splits stay identical.

Order matters: split first (scripts/make_splits.py), augment second (training transform only).

Optional cache: scripts/build_cache.py resizes every image once (EXIF-corrected, RGB) to a small
JPEG. If `cache_dir` is set in the config, images are read from there instead of data/raw, which
avoids decoding 5000x5000 px photos at every epoch. Without `cache_dir`, behavior is unchanged.
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(image_size: int, train: bool):
    """Resize + ImageNet normalization; light augmentation only when train=True."""
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    resize = T.Resize((image_size, image_size))
    if not train:
        return T.Compose([resize] + norm)
    return T.Compose([
        resize,
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2),
    ] + norm)


def cache_path(cache_dir, rel_path: str, aug: bool = False) -> Path:
    """Cached copy of `rel_path` (always saved as JPEG; the original name is kept).

    Augmented copies (scripts/augment_dataset.py) are cached under <cache_dir>/_aug/.
    """
    base = Path(cache_dir) / "_aug" if aug else Path(cache_dir)
    return base / (rel_path + ".jpg")


def _is_aug(row) -> bool:
    return bool(row.get("is_aug", False)) if hasattr(row, "get") else False


def build_cache(df: pd.DataFrame, root: str, cache_dir: str, size: int = 256,
                quality: int = 95, overwrite: bool = False, aug_root: str = "data/augmented") -> int:
    """Resize every image in `df` to size x size, applying EXIF orientation and RGB conversion.

    Returns the number of files written. The squash to a square matches get_transforms().
    Rows with is_aug = True are read from `aug_root` instead of `root`.
    """
    from tqdm import tqdm
    written = 0
    aug_flags = df["is_aug"].astype(bool) if "is_aug" in df else pd.Series(False, index=df.index)
    for rel, aug in tqdm(list(zip(df["path"], aug_flags)), desc="caching images"):
        dst = cache_path(cache_dir, rel, aug)
        if dst.exists() and not overwrite:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(Path(aug_root if aug else root) / rel) as im:
            if im.format == "JPEG":
                im.draft("RGB", (size * 2, size * 2))  # fast decode of huge JPEGs
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = im.resize((size, size), Image.Resampling.LANCZOS)
            im.save(dst, "JPEG", quality=quality)
        written += 1
    return written


class SplitDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, root: str, transform, cache_dir: str | None = None,
                 aug_root: str = "data/augmented"):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)
        self.aug_root = Path(aug_root)
        self.cache_dir = cache_dir
        self.transform = transform
        if cache_dir and len(self.frame):
            flags = (self.frame["is_aug"].astype(bool) if "is_aug" in self.frame
                     else pd.Series(False, index=self.frame.index))
            for aug in (False, True):   # check one real and one augmented row, if any
                sel = self.frame[flags == aug]
                if len(sel):
                    first = cache_path(cache_dir, sel.iloc[0]["path"], aug)
                    if not first.exists():
                        raise FileNotFoundError(
                            f"{first} not found. Run: python scripts/build_cache.py "
                            f"(or remove cache_dir from the config).")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        aug = _is_aug(row)
        if self.cache_dir:
            img = Image.open(cache_path(self.cache_dir, row["path"], aug)).convert("RGB")
        else:
            src = (self.aug_root if aug else self.root) / row["path"]
            img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        return self.transform(img), int(row["label"])


def split_frames(df: pd.DataFrame, fold: int, fraction: float, seed: int):
    """Return (train, val, test) frames.

    val = development fold `fold`; train = the other folds, optionally subsampled to
    `fraction` (stratified per class, seeded). The test set is never touched here.

    With augmented copies (column is_aug, from scripts/augment_dataset.py): validation and
    test keep real photos only; the copies of the training photos go to the training set.
    `fraction` samples real photos, then keeps only the copies of the sampled photos.
    """
    aug = df["is_aug"].astype(bool) if "is_aug" in df else pd.Series(False, index=df.index)
    is_test = df["is_test"].astype(bool)
    real, copies = df[~aug], df[aug & ~is_test]
    dev, test = real[~is_test[~aug]], real[is_test[~aug]]
    val = dev[dev["fold"] == fold]
    train = dev[dev["fold"] != fold]
    if fraction < 1.0:
        parts = [g.sample(n=max(1, round(len(g) * fraction)), random_state=seed)
                 for _, g in train.groupby("label")]
        train = pd.concat(parts)
    if len(copies):
        train = pd.concat([train, copies[copies["source"].isin(set(train["path"]))]])
    return train, val, test


def class_names_from(df: pd.DataFrame):
    return (df.drop_duplicates("label").sort_values("label")["class_name"].tolist())



def build_loaders(cfg: dict):
    """Build train/val/test DataLoaders from a merged config. Returns (loaders, class_names, sizes)."""
    df = pd.read_csv(cfg["splits_csv"])
    train, val, test = split_frames(df, cfg["fold"], cfg["fraction"], cfg["seed"])
    size = cfg["image_size"]
    cache_dir = cfg.get("cache_dir")
    aug_root = cfg.get("aug_root", "data/augmented")
    nw = cfg["num_workers"]
    mk = lambda frame, tr: DataLoader(
        SplitDataset(frame, cfg["data_root"], get_transforms(size, tr), cache_dir, aug_root),
        batch_size=cfg["batch_size"], shuffle=tr, drop_last=False,
        num_workers=nw, pin_memory=True, persistent_workers=nw > 0)
    loaders = {"train": mk(train, True), "val": mk(val, False), "test": mk(test, False)}
    sizes = {"train": len(train), "val": len(val), "test": len(test)}
    return loaders, class_names_from(df), sizes, train