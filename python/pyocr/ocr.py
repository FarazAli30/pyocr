"""High level API: ``OCR`` (engine + orientation handling), ``Result`` (one page) and ``run`` (one-liner)."""
from __future__ import annotations

import csv
import io
import json as J
import os
from dataclasses import asdict
from pathlib import Path

from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ._core import Engine
from .layout import KV, Word, analyse, blocks_md, blocks_text, ents, estimate_skew, is_kv, split_word
from .models import paths
from .orient import text_score
from .prep import deskew_image, expand_inputs, frames, mean_luma, normalise, open_image, projection_skew, rotate_cw

FORMATS = {"text": "txt", "txt": "txt", "md": "md", "markdown": "md", "json": "json", "csv": "csv"}


def _csv_text(rows):
    b = io.StringIO()
    csv.writer(b, lineterminator="\n").writerows(rows)
    return b.getvalue()



def annotate_ink(words, im):
    """Set ``Word.ink`` = share of dark pixels inside each word box (integral image, O(1) per word)."""
    if not words:
        return
    g = np.asarray(im.convert("L"), dtype=np.uint8)
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    tot, sm = hist.sum(), (hist * np.arange(256)).sum()
    wb = sb = 0.0
    best, thr = -1.0, 128
    for t in range(256):  # Otsu threshold
        wb += hist[t]
        if wb == 0 or wb == tot:
            continue
        sb += t * hist[t]
        m1, m2 = sb / wb, (sm - sb) / (tot - wb)
        v = wb * (tot - wb) * (m1 - m2) ** 2
        if v > best:
            best, thr = v, t
    dark = (g <= thr).astype(np.int32)
    ii = np.zeros((g.shape[0] + 1, g.shape[1] + 1), dtype=np.int64)
    ii[1:, 1:] = dark.cumsum(0).cumsum(1)
    H, W = g.shape
    for w in words:
        x0, y0, x1, y1 = max(0, w.box[0]), max(0, w.box[1]), min(W, w.box[2]), min(H, w.box[3])
        if x1 > x0 and y1 > y0:
            w.ink = float(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) / ((x1 - x0) * (y1 - y0))


class Result:
    """OCR result of one page.

    ``text``  reading-order text (blank line between blocks, tables tab-separated)
    ``md()``  Markdown: headings, paragraphs, lists and pipe tables in reading order
    ``csv()`` the tables as CSV (see :meth:`csv`)
    ``json()`` everything: words, lines, blocks, tables, key/values, entities
    """

    def __init__(self, words, im, rotation=0, skew=0.0, fix_numbers=True):
        self.words, self.im, self.size = words, im, im.size
        annotate_ink(words, im)
        self.rotation, self.skew = rotation, round(skew, 2)  # degrees clockwise applied to the input / measured tilt removed
        self.blocks_, self.tables_ = analyse(words, fix_numbers)
        self.elements = self.blocks_
        self.tables = [t.rows for t in self.tables_]
        self.corrections = [dict(c, table=i) for i, t in enumerate(self.tables_) for c in t.corrections]
        self.lines = []
        for b in self.blocks_:
            if b.kind == "table":
                self.lines += [("\t".join(r), b.box) for r in b.table.rows]
            else:
                self.lines += [(l.text, l.box) for l in b.lines]
        self.text = blocks_text(self.blocks_)
        self.blocks = [b.text.replace("\n", " ") if b.kind != "table" else "\n".join("\t".join(r) for r in b.table.rows) for b in self.blocks_]
        kv = {}
        for t, _ in self.lines:
            m = KV.match(t)
            if m and is_kv(t):
                k = m.group(1).strip()
                n, key = 2, k
                while key in kv:
                    key, n = f"{k} ({n})", n + 1
                kv[key] = m.group(2).strip()
        self.kv = kv
        self.entities = ents(self.text)
        self.pages = [self]

    # ---- formats
    def md(self):
        return blocks_md(self.blocks_)

    def csv(self, table=None):
        """CSV text.  ``table=i`` gives one table; default is all tables (blank line between them).

        If the page has no table, every text line becomes one row so the output is never empty."""
        if table is not None:
            return _csv_text(self.tables[table])
        if not self.tables:
            return _csv_text([[t] for t, _ in self.lines])
        return "\n".join(_csv_text(t) for t in self.tables)

    def to_dict(self):
        def el(b):
            d = {"type": b.kind, "box": list(b.box) if b.box else None}
            if b.kind == "heading":
                d.update(level=b.level, text=b.text)
            elif b.kind == "list":
                d.update(ordered=b.ordered, items=b.items)
            elif b.kind == "table":
                d.update(rows=b.table.rows)
            else:
                d.update(text=b.text)
            return d

        return {
            "size": list(self.size),
            "rotation": self.rotation,
            "skew": self.skew,
            "text": self.text,
            "blocks": self.blocks,
            "elements": [el(b) for b in self.blocks_],
            "lines": [{"text": t, "box": list(b)} for t, b in self.lines],
            "words": [asdict(w) for w in self.words],
            "tables": self.tables,
            "key_values": self.kv,
            "entities": self.entities,
            "corrections": self.corrections,
        }

    def json(self, **k):
        return J.dumps(self.to_dict(), ensure_ascii=False, **k)

    def draw(self, p=None):
        """Overlay of words (red), tables (green) and text (blue) on the page as OCR saw it."""
        im = self.im.copy()
        d = ImageDraw.Draw(im)
        for t in self.tables_:
            d.rectangle(t.box, outline="green", width=3)
        for w in self.words:
            d.rectangle(w.box, outline="red", width=2)
            d.text((w.box[0], max(0, w.box[1] - 12)), w.text, fill="blue")
        return im.save(p) if p else im

    def __repr__(self):
        return f"<Result {self.size[0]}x{self.size[1]} words={len(self.words)} tables={len(self.tables)} rotation={self.rotation} skew={self.skew}>"


class Document:
    """Several pages (multi-page TIFF, animated GIF, ...).  Same output methods as :class:`Result`."""

    def __init__(self, pages):
        self.pages = pages

    @property
    def text(self):
        return "\f".join(p.text for p in self.pages)

    @property
    def tables(self):
        return [t for p in self.pages for t in p.tables]

    def md(self):
        return "\n\n---\n\n".join(p.md() for p in self.pages)

    def csv(self, table=None):
        if table is not None:
            return _csv_text(self.tables[table])
        if not self.tables:
            return "\n".join(p.csv() for p in self.pages)
        return "\n".join(_csv_text(t) for t in self.tables)

    def to_dict(self):
        return {"pages": [p.to_dict() for p in self.pages]}

    def json(self, **k):
        return J.dumps(self.to_dict(), ensure_ascii=False, **k)

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, i):
        return self.pages[i]

    def __iter__(self):
        return iter(self.pages)


class OCR:
    """OCR engine.

    auto_rotate  detect pages that are sideways / upside-down (90/180/270) and fix them
    deskew       straighten slightly tilted pages
    fix_numbers  repair "38.500" -> "38,500" in table columns that otherwise use thousands commas
    max_side     larger images are scaled down to this many pixels on the long side
    """

    def __init__(self, auto_rotate=True, deskew=True, fix_numbers=True, max_side=4000):
        self.e = Engine(*paths())
        self.auto_rotate, self.deskew, self.fix_numbers, self.max_side = auto_rotate, deskew, fix_numbers, max_side

    # ---- engine passes
    def _pass(self, im):
        w, h = im.size
        raw = self.e.run(im.tobytes(), w, h)
        words = []
        for li, (_ang, ws) in enumerate(raw):
            for t, b, chars in ws:
                words += split_word(t, b, chars, li)
        score, q = text_score([x.text for x in words])
        return {"words": words, "score": score, "q": q, "im": im}

    def _probe(self, im):
        """Cheap detection-only look: (fraction of word blobs that are tall, number of blobs, typical text height)."""
        w, h = im.size
        boxes = [b for b in self.e.probe(im.tobytes(), w, h) if (b[2] - b[0]) > 4 and (b[3] - b[1]) > 4]
        if len(boxes) < 3:
            return 0.0, len(boxes), None
        tall = sum(1 for b in boxes if (b[3] - b[1]) > 1.3 * (b[2] - b[0])) / len(boxes)
        return tall, len(boxes), median(min(b[2] - b[0], b[3] - b[1]) for b in boxes)

    @staticmethod
    def _rescale(im, th):
        """The recogniser is most accurate when text is ~14 px tall (measured: F1 0.97 vs 0.87 at 22 px).
        Big text (retina screenshots, phone photos) is shrunk; very small text is enlarged."""
        if th is None:
            return im
        if th > 20:
            s = max(14.0 / th, 256.0 / min(im.size)) if min(im.size) > 256 else 1.0
            s = min(s, 1.0)
        elif th < 8:
            s = min(3.0, 12.0 / th)
        else:
            return im
        if abs(s - 1) < 0.05:
            return im
        return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS if s < 1 else Image.BICUBIC)

    def _best(self, im, rots):
        best = None
        for r in rots:
            t = self._pass(rotate_cw(im, r))
            t["rot"] = r
            if best is None or t["score"] > best["score"] * (1.0 if r else 1.0) + (0 if best["rot"] != 0 else 0.25 * abs(best["score"]) + 3):
                best = t
        return best

    def _orient(self, im, tall, n):
        """Return the best pass (words + the image they refer to) after fixing 90/180/270 rotation."""
        if not self.auto_rotate:
            r = self._pass(im)
            r["rot"] = 0
            return r
        if tall >= 0.5:
            return self._best(im, [0, 90, 270])
        base = self._pass(im)
        base["rot"] = 0
        if n < 3 and len(base["words"]) < 3:
            return base
        if self._confident(base):
            return base
        best = base
        for rots in ([180], [90, 270]):  # cheapest likely fix first
            for r in rots:
                t = self._pass(rotate_cw(im, r))
                t["rot"] = r
                if t["score"] > best["score"] * 1.25 + 3:
                    best = t
            if self._confident(best):
                break
        return best

    @staticmethod
    def _confident(p):
        """Real text scores ~2.5+ per token with >90% plausible tokens; upside-down garbage scores ~1.3 at ~75%."""
        n = len(p["words"])
        return n >= 3 and p["q"] >= 0.9 and p["score"] / n >= 2.2

    def _page(self, im):
        im = normalise(im, self.max_side)
        tall, n, th = self._probe(im)
        im = self._rescale(im, th)
        # light-on-dark pages: compare against the inverted page
        if mean_luma(im) < 100:
            inv = ImageOps.invert(im)
            a, b = self._orient(im, tall, n), self._orient(inv, tall, n)
            best = b if b["score"] > a["score"] * 1.05 else a
            if best is b:
                im = inv
        else:
            best = self._orient(im, tall, n)
        rot = best["rot"]
        cur = rotate_cw(im, rot)
        skew = 0.0
        if self.deskew:
            for _ in range(2):  # measure, straighten, re-measure
                a = estimate_skew(best["words"])
                if a is None:
                    a = projection_skew(cur)
                if abs(a) < 0.6 or abs(a) > 40:
                    break
                cand = self._pass(deskew_image(cur, a))
                if cand["score"] >= best["score"] * 0.97:
                    best, cur, skew = cand, cand["im"], skew + a
                else:
                    break
        return Result(best["words"], cur, rot, skew, self.fix_numbers)

    # ---- public
    def __call__(self, img, page=None):
        """OCR one image.  Returns a :class:`Result`, or a :class:`Document` for multi-page files (TIFF, GIF).

        ``page`` selects one frame (0-based) of a multi-page image."""
        im = open_image(img)
        fr = frames(im)
        if page is not None:
            fr = [fr[page]]
        res = [self._page(f) for f in fr]
        return res[0] if len(res) == 1 else Document(res)


_o = None
_EXT = {"txt": "txt", "md": "md", "json": "json", "csv": "csv"}


def _render(r, k):
    return {"txt": lambda: r.text, "md": r.md, "json": lambda: r.json(indent=1), "csv": r.csv}[k]()


def _dest(src, out, k, used, many):
    """Where to write the output for ``src``.  ``out``: None (next to the input), a folder or a file."""
    stem = Path(src).stem if isinstance(src, (str, os.PathLike)) else "output"
    name = f"{stem}.{k}"
    if out is None:
        if not isinstance(src, (str, os.PathLike)):
            return None
        return Path(src).with_suffix("." + k)
    o = Path(out)
    is_dir = o.is_dir() or str(out).endswith(("/", "\\")) or (not o.suffix and not o.exists()) or many
    if is_dir:
        o.mkdir(parents=True, exist_ok=True)
        p = o / name
        n = 2
        while p in used:  # a.png and a.jpg in one folder
            p = o / f"{stem}_{n}.{k}"
            n += 1
        return p
    o.parent.mkdir(parents=True, exist_ok=True)
    return o


def _write(r, src, out, k, used, many):
    s = _render(r, k)
    p = _dest(src, out, k, used, many)
    if p is None:
        return s, []
    used.add(p)
    written = []
    if k == "csv" and len(r.tables) > 1:  # one file per table
        for i, t in enumerate(r.tables, 1):
            q = p.with_name(f"{p.stem}_table{i}.csv")
            q.write_text(_csv_text(t), encoding="utf-8-sig")  # BOM so Excel reads UTF-8 (€, accents) correctly
            written.append(q)
    else:
        p.write_text(s, encoding="utf-8-sig" if k == "csv" else "utf-8")
        written.append(p)
    return s, written


def run(img, fmt="text", out=None, save=True, ocr=None):
    """One-liner.

    img   a path, a folder, a glob (``"scans/*.png"``), a list of those, bytes, a PIL image or an array
    fmt   ``"text" | "md" | "json" | "csv"`` or a list of them
    out   folder or file to write to (default: next to the input).  Folders are created.
    save  write files (only for path inputs).  Tables: ``x.csv``, or ``x_table1.csv`` ... for several.

    Returns the text for one image and one format; a dict ``{path: text}`` for several images,
    and ``{fmt: text}`` for several formats.
    """
    global _o
    fmts = [fmt] if isinstance(fmt, str) else list(fmt)
    keys = []
    for f in fmts:
        k = FORMATS.get(str(f).lower())
        if not k:
            raise ValueError("fmt must be text|md|json|csv")
        keys.append(k)
    inputs = expand_inputs(img)
    if not inputs:
        raise FileNotFoundError(f"no images found for {img!r}")
    many = len(inputs) > 1
    o = ocr or _o or OCR()
    if ocr is None:
        _o = o
    used, results = set(), {}
    for src in inputs:
        r = o(src)
        outs = {}
        for k in keys:
            if save and isinstance(src, (str, os.PathLike)):
                outs[k], _ = _write(r, src, out, k, used, many)
            else:
                outs[k] = _render(r, k)
        results[str(src) if isinstance(src, (str, os.PathLike)) else f"image{len(results) + 1}"] = outs[keys[0]] if len(keys) == 1 else outs
    return next(iter(results.values())) if not many else results
