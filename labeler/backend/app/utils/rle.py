import numpy as np


def encode_rle(mask: np.ndarray) -> dict:
    """COCO uncompressed, column-major RLE, computed with vector operations."""
    pixels = np.asarray(mask, dtype=bool).ravel(order="F")
    if pixels.size == 0:
        counts = [0]
    else:
        changes = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
        counts = np.diff(np.concatenate(([0], changes, [pixels.size]))).tolist()
        if pixels[0]:
            counts.insert(0, 0)
    return {"size": list(mask.shape), "counts": counts}


def decode_counts_string(s: str) -> list[int]:
    """COCO compressed RLE counts string (pycocotools ``rleToString``) -> run lengths."""
    counts: list[int] = []
    p, n = 0, len(s)
    while p < n:
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def decode_rle(rle: dict) -> np.ndarray:
    """COCO RLE (compressed string or uncompressed list counts, column-major) -> bool mask (h, w)."""
    h, w = (int(v) for v in rle["size"])
    counts = rle["counts"]
    if isinstance(counts, (bytes, bytearray)):
        counts = counts.decode("ascii")
    if isinstance(counts, str):
        counts = decode_counts_string(counts)
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    flat = np.repeat(values, np.asarray(counts, dtype=np.int64))
    if flat.size != h * w:
        raise ValueError(f"RLE covers {flat.size} pixels, expected {h}x{w}")
    return flat.reshape((w, h)).T
