"""Duplicate detection helpers (perceptual hashes that survive rotation and mirroring).

Each image gets a 64-bit perceptual hash (pHash) for each of its 8 dihedral variants
(4 rotations x mirror). The distance between images a and b is the smallest Hamming distance
between a's plain hash and any variant of b, so a mirrored or rotated copy counts as a
near-duplicate (a plain pHash misses those).
"""
import hashlib
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_T = Image.Transpose
# identity, rot90, rot180, rot270, mirror, mirror+rot90, mirror+rot180, mirror+rot270
_VARIANTS = [
    [], [_T.ROTATE_90], [_T.ROTATE_180], [_T.ROTATE_270],
    [_T.FLIP_LEFT_RIGHT], [_T.FLIP_LEFT_RIGHT, _T.ROTATE_90],
    [_T.FLIP_LEFT_RIGHT, _T.ROTATE_180], [_T.FLIP_LEFT_RIGHT, _T.ROTATE_270],
]
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def open_small(path: Path, max_side: int = 512) -> Image.Image:
    """Open, apply EXIF orientation, convert to RGB. JPEG draft mode makes huge photos fast."""
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", (max_side, max_side))
    return ImageOps.exif_transpose(im).convert("RGB")


def dihedral_hashes(im: Image.Image) -> np.ndarray:
    """(8,) uint64: pHash of the 8 dihedral variants; index 0 is the image itself."""
    small = im.copy()
    small.thumbnail((256, 256))
    out = []
    for ops in _VARIANTS:
        v = small
        for op in ops:
            v = v.transpose(op)
        bits = imagehash.phash(v).hash.flatten()
        out.append(np.packbits(bits).view(">u8")[0])
    return np.array(out, dtype=np.uint64)


def _popcount(x: np.ndarray) -> np.ndarray:
    return _POP[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def distance_matrix(h: np.ndarray) -> np.ndarray:
    """h: (n, 8) uint64. Returns (n, n) min Hamming distance over all variant pairs."""
    n = len(h)
    best = np.full((n, n), 64, dtype=np.uint8)
    for v in range(h.shape[1]):
        d = _popcount(np.bitwise_xor(h[:, 0][:, None], h[:, v][None, :])).astype(np.uint8)
        np.minimum(best, d, out=best)
    return np.minimum(best, best.T)


def union_find_groups(n: int, pairs):
    """Connected components of the pair graph. Returns an (n,) array of group ids 0..G-1."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])
