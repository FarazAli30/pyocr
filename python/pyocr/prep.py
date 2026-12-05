"""Image loading / normalisation: anything Pillow (or numpy) can give us -> clean RGB frames."""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageSequence

Image.MAX_IMAGE_PIXELS = None  # we downscale ourselves; don't choke on big scans

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".jfif", ".ppm", ".pgm"}


def _from_array(a: np.ndarray) -> Image.Image:
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.dtype != np.uint8:
        if a.dtype == np.bool_:
            a = a.astype(np.uint8) * 255
        elif a.dtype.kind == "f":
            a = np.clip(a * (255.0 if a.max(initial=0) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        elif a.dtype == np.uint16:
            a = (a // 257).astype(np.uint8)
        else:
            a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        return Image.fromarray(a, "L")
    if a.ndim == 3 and a.shape[2] in (3, 4):
        return Image.fromarray(a, "RGB" if a.shape[2] == 3 else "RGBA")
    raise ValueError(f"unsupported array shape {a.shape}")


def open_image(img) -> Image.Image:
    """Open a path / bytes / file object / ndarray / PIL image."""
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, np.ndarray):
        return _from_array(img)
    if isinstance(img, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(img)))
    if hasattr(img, "read"):
        return Image.open(io.BytesIO(img.read()))
    p = Path(os.fspath(img))
    if not p.exists():
        raise FileNotFoundError(f"image not found: {p}")
    return Image.open(p)


def frames(im: Image.Image) -> list[Image.Image]:
    """All pages/frames of an image (multi-page TIFF, animated GIF/WebP), each fully loaded."""
    n = getattr(im, "n_frames", 1)
    if n <= 1:
        im.load()
        return [im]
    out = []
    for f in ImageSequence.Iterator(im):
        out.append(f.copy())
    return out


def _flatten_alpha(im: Image.Image) -> Image.Image:
    """Composite transparency onto a background that keeps the text visible.

    A plain ``convert('RGB')`` turns transparent pixels black, which makes black text on a
    transparent PNG vanish.  We pick white for dark content and black for light content.
    """
    im = im.convert("RGBA")
    rgb, alpha = im.convert("RGB"), im.getchannel("A")
    a = np.asarray(alpha)
    if a.min() == 255:
        return rgb
    op = a > 16
    if not op.any():
        return Image.new("RGB", im.size, "white")
    luma = np.asarray(rgb.convert("L"))[op].astype(np.float32)
    bg = "white" if luma.mean() < 140 else "black"
    out = Image.new("RGB", im.size, bg)
    out.paste(rgb, mask=alpha)
    return out


def to_rgb(im: Image.Image) -> Image.Image:
    """Any Pillow mode -> 8-bit RGB (alpha flattened, 16/32-bit scaled, CMYK converted)."""
    mode = im.mode
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info):
        return _flatten_alpha(im)
    if mode in ("I", "I;16", "I;16L", "I;16B", "I;16N", "F"):
        a = np.asarray(im).astype(np.float32)
        lo, hi = float(a.min()), float(a.max())
        a = (a - lo) * (255.0 / (hi - lo)) if hi > lo else np.zeros_like(a)
        return Image.fromarray(a.astype(np.uint8), "L").convert("RGB")
    if mode == "1":
        return im.convert("L").convert("RGB")
    return im.convert("RGB")


def normalise(im: Image.Image, max_side: int = 4000, upscale_below: int = 500) -> Image.Image:
    try:
        im = ImageOps.exif_transpose(im)  # honours the camera's orientation flag
    except Exception:
        pass
    im = to_rgb(im)
    w, h = im.size
    m = max(w, h)
    if m > max_side:
        s = max_side / m
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    elif m < upscale_below:
        s = upscale_below / m
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    w, h = im.size
    if w < 64 or h < 64:  # the detector needs a minimum canvas
        c = Image.new("RGB", (max(w, 64), max(h, 64)), _bg_colour(im))
        c.paste(im, (0, 0))
        im = c
    return im


def _bg_colour(im: Image.Image) -> tuple:
    """Median colour of the image border = the page background."""
    a = np.asarray(im.convert("RGB"))
    b = max(1, min(a.shape[0], a.shape[1]) // 50)
    edge = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(edge, axis=0))


def mean_luma(im: Image.Image) -> float:
    s = im.copy()
    s.thumbnail((256, 256))
    return float(np.asarray(s.convert("L")).mean())


def rotate_cw(im: Image.Image, deg: int) -> Image.Image:
    """Rotate by a multiple of 90 degrees, clockwise."""
    deg %= 360
    return {0: im, 90: im.transpose(Image.ROTATE_270), 180: im.transpose(Image.ROTATE_180), 270: im.transpose(Image.ROTATE_90)}[deg]


def deskew_image(im: Image.Image, angle: float) -> Image.Image:
    """Rotate counter-clockwise by ``angle`` degrees (use the *measured* clockwise tilt), filling with the page colour."""
    return im.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=_bg_colour(im))


def expand_inputs(x) -> list:
    """A path, directory, glob pattern or list of those -> list of inputs (non-path objects pass through)."""
    import glob

    if isinstance(x, (list, tuple)):
        out = []
        for i in x:
            out.extend(expand_inputs(i))
        return out
    if isinstance(x, (str, os.PathLike)):
        s = os.fspath(x)
        p = Path(s)
        if p.is_dir():
            return sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS and q.is_file())
        if not p.exists() and any(c in s for c in "*?["):
            return [Path(q) for q in sorted(glob.glob(s, recursive=True)) if Path(q).suffix.lower() in IMAGE_EXTS]
        return [p]
    return [x]


def projection_skew(im: Image.Image, limit: float = 20.0) -> float:
    """Clockwise tilt in degrees from the pixels alone (projection profile): the angle at which the text rows are sharpest.

    Used when the engine's own line grouping is too fragmented to measure a baseline (sparse / table-like pages)."""
    s = im.convert("L")
    s.thumbnail((700, 700))
    a = np.asarray(s, dtype=np.uint8)
    if a.std() < 5:
        return 0.0
    hist = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    tot, sm = hist.sum(), (hist * np.arange(256)).sum()
    wb = sb = 0.0
    best, thr = -1.0, 128
    for t in range(256):
        wb += hist[t]
        if wb == 0 or wb == tot:
            continue
        sb += t * hist[t]
        v = wb * (tot - wb) * (sb / wb - (sm - sb) / (tot - wb)) ** 2
        if v > best:
            best, thr = v, t
    ink = a <= thr
    if ink.mean() > 0.5:  # light text on dark: flip so that ink is the minority
        ink = ~ink
    ink_img = Image.fromarray((ink * 255).astype(np.uint8))

    def sharp(angle):
        r = np.asarray(ink_img.rotate(angle, resample=Image.NEAREST, expand=False)) > 0
        rows = r.sum(axis=1).astype(np.float64)
        return float((np.diff(rows) ** 2).sum())

    base = sharp(0.0)
    coarse = max(np.arange(-limit, limit + 0.01, 1.0), key=sharp)
    fine = max(np.arange(coarse - 1.0, coarse + 1.01, 0.1), key=sharp)
    if abs(fine) < 0.6 or sharp(fine) < 1.1 * base:
        return 0.0
    return float(fine)
