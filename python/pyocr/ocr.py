"""High level API: ``OCR`` (engine + orientation handling), ``Result`` (one page) and ``run`` (one-liner)."""
from __future__ import annotations

import csv
import hashlib
import io
import json as J
import os
import time
from dataclasses import asdict
from pathlib import Path

from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import cache as _cache
from ._core import Engine
from .layout import KV, Word, analyse, group_lines, split_segments, union, blocks_md, blocks_text, ents, estimate_skew, is_kv, split_word
from .grid import Grid, find_grids
from .layout_model import Layout, Region
from . import langs as _langs
from .models import layout_path, paths, rec_path
from .recog_model import Recognizer
from .orient import text_score
from .prep import deskew_image, expand_inputs, frames, mean_luma, normalise, open_image, projection_skew, rotate_cw

FORMATS = {"text": "txt", "txt": "txt", "md": "md", "markdown": "md", "json": "json", "csv": "csv"}


def _csv_encoding(text):
    """Plain UTF-8 for ASCII-only CSVs (pandas / scripts see clean headers); UTF-8 with BOM only when there is non-ASCII
    text (accents, €, Arabic ...), because Excel needs the BOM to read those correctly."""
    return "utf-8" if text.isascii() else "utf-8-sig"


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
            w.ink = round(float(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) / ((x1 - x0) * (y1 - y0)), 4)


class Result:
    """OCR result of one page.

    ``text``  reading-order text (blank line between blocks, tables tab-separated)
    ``md()``  Markdown: headings, paragraphs, lists and pipe tables in reading order
    ``csv()`` the tables as CSV (see :meth:`csv`)
    ``json()`` everything: words, lines, blocks, tables, key/values, entities
    """

    def __init__(self, words, im, rotation=0, skew=0.0, fix_numbers=True, steps=None, size=None, loader=None, frame=0, regions=None, furniture="comment", layout="", figures="quote", grids=None):
        self.words, self._im, self._loader = words, im, loader
        self.size = im.size if im is not None else tuple(size)
        self.steps, self.frame = list(steps or []), frame
        if im is not None:
            annotate_ink(words, im)
        self.timing = {}
        self.rotation, self.skew = rotation, round(skew, 2)  # degrees clockwise applied to the input / measured tilt removed
        self.regions, self.furniture_mode, self.layout, self.figures, self.grids = list(regions or []), furniture, layout, figures, list(grids or [])
        self.blocks_, self.tables_ = analyse(words, fix_numbers, self.regions or None, self.grids or None, self.size)
        self.furniture = [(b.role, b.text, b.box) for b in self.blocks_ if b.kind == "furniture"]
        self.elements = self.blocks_
        self.tables = [t.rows for t in self.tables_]
        self.corrections = [dict(c, table=i) for i, t in enumerate(self.tables_) for c in t.corrections]
        self.lines = []
        for b in self.blocks_:
            if b.kind == "table":
                self.lines += [("\t".join(r), b.box) for r in b.table.rows]
            elif b.kind != "furniture" or furniture == "keep":
                self.lines += [(l.text, l.box) for l in b.lines]
        self.text = blocks_text(self.blocks_, furniture, figures)
        self.blocks = [b.text.replace("\n", " ") if b.kind != "table" else "\n".join("\t".join(r) for r in b.table.rows) for b in self.blocks_ if b.kind != "furniture" or furniture == "keep"]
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

    @property
    def im(self):
        """The page as OCR saw it (rotated / straightened / scaled).  Restored on demand for cached results."""
        if self._im is None:
            if self._loader is None:
                raise RuntimeError("page image is not available for this cached result; use cache=False")
            self._im = self._loader()
        return self._im

    def _payload(self):
        return {"frame": self.frame, "size": list(self.size), "rotation": self.rotation, "skew": self.skew, "steps": self.steps, "layout": self.layout,
                "regions": [[g.role, g.label, g.score, list(g.box)] for g in self.regions],
                "grids": [[g.xs, g.ys] for g in self.grids],
                "words": [[w.text, list(w.box), w.line, w.ink, int(w.rtl)] for w in self.words]}

    # ---- formats
    def md(self, faithful=False, reflow=True, escape=True):
        """Markdown.  ``faithful=True`` keeps every line break and character exactly as in ``text``
        (only headings / lists / tables get their Markdown markers)."""
        if faithful:
            reflow = escape = False
        return blocks_md(self.blocks_, reflow, escape, self.furniture_mode, self.figures)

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
            if b.role:
                d["role"] = b.role
            return d

        return {
            "size": list(self.size),
            "rotation": self.rotation,
            "skew": self.skew,
            "text": self.text,
            "blocks": self.blocks,
            "elements": [el(b) for b in self.blocks_],
            "layout": self.layout,
            "grids": [{"xs": g.xs, "ys": g.ys} for g in self.grids],
            "regions": [{"role": g.role, "label": g.label, "score": g.score, "box": list(g.box)} for g in self.regions],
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

    def md(self, **k):
        return "\n\n---\n\n".join(p.md(**k) for p in self.pages)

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
    lang         "en" (default, Latin) or an Arabic-script language: "ar", "ur", "sd", "fa" (a list like ["ar", "en"] works too)
    digits       "keep" the digits as recognised, or "ascii" (convert Arabic-Indic / Persian digits to 0-9)
    rec_model    path of the Arabic-script .rten model (default: the model folder)
    max_side     larger images are scaled down to this many pixels on the long side
    layout       layout model: "auto" (use one if found in the model folder), "doclaynet" | "publaynet" | "cdla", a .rten path, or None
    figures      text found inside figures: "quote" (as a blockquote) or "skip" (only a <!-- figure --> marker)
    furniture    page headers/footers in Markdown: "comment" (HTML comment), "strip" or "keep"
    cache        remember results by image *content*: the same unchanged image is instant the second time
                 (``PYOCR_CACHE=0`` turns it off globally; ``pyocr.cache_clear()`` empties it)
    """

    def __init__(self, auto_rotate=True, deskew=True, fix_numbers=True, max_side=4000, cache=True, layout="auto", layout_conf=0.25, furniture="comment", figures="quote", lang="en", digits="keep", rec_model=None):
        self.e = Engine(*paths())
        codes = [_langs.get(c) for c in ([lang] if isinstance(lang, str) else list(lang))]
        self.lang = next((l for l in codes if l.code in _langs.ARABIC_SCRIPT), codes[0])  # the Arabic-script model also reads Latin text and digits
        if digits not in ("keep", "ascii"):
            raise ValueError("digits must be keep | ascii")
        self.digits = digits
        self.rec = Recognizer(rec_path(rec_model)) if self.lang.code in _langs.ARABIC_SCRIPT else None
        lp = layout_path(layout)
        self.layout = Layout(lp, layout_conf) if lp else None
        if furniture not in ("comment", "strip", "keep"):
            raise ValueError("furniture must be comment | strip | keep")
        if figures not in ("quote", "skip"):
            raise ValueError("figures must be quote | skip")
        self.furniture, self.figures = furniture, figures
        self.auto_rotate, self.deskew, self.fix_numbers, self.max_side = auto_rotate, deskew, fix_numbers, max_side
        self.cache = bool(cache) and os.environ.get("PYOCR_CACHE", "1") != "0"
        self._passes = 0

    # ---- engine passes
    CHUNK_ASPECT = float(os.environ.get("PYOCR_REC_ASPECT", "7.0"))  # max width / height of one recognition crop

    @staticmethod
    def _rec_lines(boxes):
        """Group word boxes into text lines by vertical OVERLAP.  (Centre distance fails for Arabic: words with tall
        alef/lam strokes and short words on the same baseline have very different centres.)"""
        lines = []
        for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
            best, bo = None, 0.0
            for ln in lines[-6:]:
                ov = min(ln["y1"], b[3]) - max(ln["y0"], b[1])
                r = ov / max(1.0, min(b[3] - b[1], ln["y1"] - ln["y0"]))
                if r > bo:
                    best, bo = ln, r
            if best is not None and bo >= 0.5:
                best["items"].append(b)
                n = len(best["items"])
                best["y0"] = (best["y0"] * (n - 1) + b[1]) / n
                best["y1"] = (best["y1"] * (n - 1) + b[3]) / n
            else:
                lines.append({"y0": float(b[1]), "y1": float(b[3]), "items": [b]})
        lines.sort(key=lambda l: l["y0"])
        return [(l["items"], round(l["y0"]), round(l["y1"])) for l in lines]

    def _chunks(self, seg):
        """Split a run of word boxes into pieces whose crop aspect ratio stays within what the model handles."""
        chunks = [[seg[0]]]
        for b in seg[1:]:
            cur = chunks[-1] + [b]
            u = (min(x[0] for x in cur), min(x[1] for x in cur), max(x[2] for x in cur), max(x[3] for x in cur))
            if (u[2] - u[0]) / max(1, u[3] - u[1]) > self.CHUNK_ASPECT:
                chunks.append([b])
            else:
                chunks[-1].append(b)
        return chunks

    def _pass_rec(self, im):
        """Arabic-script pass: detect word blobs, group them into lines / segments, recognise every segment."""
        self._passes += 1
        w, h = im.size
        boxes = [tuple(int(round(v)) for v in b) for b in self.e.probe(im.tobytes(), w, h) if b[2] - b[0] > 3 and b[3] - b[1] > 3]
        if not boxes:
            return {"words": [], "score": 0.0, "q": 0.0, "im": im}
        med = median(b[3] - b[1] for b in boxes)
        keep = [b for b in boxes if (b[3] - b[1]) >= 0.45 * med or (b[2] - b[0]) >= 0.8 * med]  # drop lone diacritic dots
        words, probs = [], []
        for li, (items, band0, band1) in enumerate(self._rec_lines(keep)):
            lh = median(b[3] - b[1] for b in items)
            items.sort(key=lambda b: b[0])
            segs, edge = [[items[0]]], items[0][2]
            for b in items[1:]:
                if b[0] - edge > 1.6 * lh:  # a wide gap: a different cell / column
                    segs.append([b])
                else:
                    segs[-1].append(b)
                edge = max(edge, b[2])
            for seg in segs:
                for chunk in self._chunks(seg):  # very long lines are recognised in pieces (the model degrades past ~7:1)
                    x0, y0, x1, y1 = (min(b[0] for b in chunk), min(b[1] for b in chunk), max(b[2] for b in chunk), max(b[3] for b in chunk))
                    sh = y1 - y0
                    py = round(0.25 * sh)
                    # crop exactly the chunk (+2 px) and add the horizontal margin as plain background: any real pixels beyond
                    # the chunk belong to the neighbouring words and would be read as stray letters
                    cb = (max(0, x0 - 2), max(0, y0 - py), min(w, x1 + 2), min(h, y1 + py))
                    crop = im.crop(cb)
                    m = max(2, round(0.3 * sh))
                    edge = np.asarray(crop)[[0, -1]].reshape(-1, 3)
                    canvas = Image.new("RGB", (crop.width + 2 * m, crop.height), tuple(int(v) for v in np.median(edge, axis=0)))
                    canvas.paste(crop, (m, 0))
                    ws, pr = self.rec.words(canvas, cb[0] - m, band0, band1, self.lang, self.digits, [(b[0], b[2]) for b in sorted(chunk)])  # one vertical band per line
                    for wd in ws:
                        wd.line = li
                    words += ws
                    probs += pr
        score = float(sum(probs))
        return {"words": words, "score": score, "q": score / len(probs) if probs else 0.0, "im": im}

    def _pass(self, im):
        if self.rec:
            return self._pass_rec(im)
        self._passes += 1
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

    def _confident(self, p):
        """Real text scores ~2.5+ per token with >90% plausible tokens; upside-down garbage scores ~1.3 at ~75%."""
        n = len(p["words"])
        if self.rec:  # mean CTC probability of the recognised characters
            return n >= 3 and p["q"] >= 0.9
        return n >= 3 and p["q"] >= 0.9 and p["score"] / n >= 2.2

    def _page(self, im):
        steps = []
        im = normalise(im, self.max_side)
        tall, n, th = self._probe(im)
        scaled = im if self.rec else self._rescale(im, th)  # the Arabic-script crops are resized to the model height anyway
        if scaled.size != im.size:
            steps.append(["resize", list(scaled.size)])
        im = scaled
        # light-on-dark pages: compare against the inverted page
        if mean_luma(im) < 100:
            inv = ImageOps.invert(im)
            a, b = self._orient(im, tall, n), self._orient(inv, tall, n)
            best = b if b["score"] > a["score"] * 1.05 else a
            if best is b:
                im = inv
                steps.append(["invert"])
        else:
            best = self._orient(im, tall, n)
        rot = best["rot"]
        if rot:
            steps.append(["rot", rot])
        cur = rotate_cw(im, rot)
        skew = 0.0
        if self.deskew:
            for _ in range(2):  # measure, straighten, re-measure
                a = projection_skew(cur) if self.rec else estimate_skew(best["words"])  # tilted cursive lines are not grouped reliably
                if a is None:
                    a = projection_skew(cur)
                if abs(a) < 0.6 or abs(a) > 40:
                    break
                cand = self._pass(deskew_image(cur, a))
                if cand["score"] >= best["score"] * 0.97:
                    best, cur, skew = cand, cand["im"], skew + a
                    steps.append(["deskew", a])
                else:
                    break
        regions = self.layout(cur) if self.layout else None
        return Result(best["words"], cur, rot, skew, self.fix_numbers, steps, regions=regions, furniture=self.furniture, layout=self.layout.id if self.layout else "", figures=self.figures, grids=find_grids(cur))

    # ---- cache helpers
    def _key(self, img, page):
        """Content hash of the input + everything that changes what the engine returns.  None = not cacheable."""
        h = hashlib.sha256()
        if isinstance(img, (str, os.PathLike)):
            p = Path(os.fspath(img))
            if not p.is_file():
                return None
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        elif isinstance(img, (bytes, bytearray, memoryview)):
            h.update(bytes(img))
        elif isinstance(img, Image.Image):
            if getattr(img, "n_frames", 1) > 1:
                return None
            h.update(f"{img.mode}{img.size}".encode() + img.tobytes())
        elif isinstance(img, np.ndarray):
            h.update(f"{img.dtype}{img.shape}".encode() + np.ascontiguousarray(img).tobytes())
        else:
            return None
        opts = f"{_cache.ENGINE_VERSION}|{_cache.models_id()}|{self.auto_rotate}|{self.deskew}|{self.max_side}|{page}|{self.layout.id if self.layout else '-'}|{self.lang.code}|{self.rec.id if self.rec else '-'}|{self.digits}"
        h.update(opts.encode())
        return h.hexdigest()

    def _restore(self, pg, img):
        """Rebuild a Result from cached words: no neural-network pass, only the (fast) layout step."""
        words = [Word(t, tuple(b), ln, ink, bool(r[0]) if r else False) for t, b, ln, ink, *r in pg["words"]]
        frame, steps, max_side = pg["frame"], pg["steps"], self.max_side

        def loader():
            im = normalise(frames(open_image(img))[frame], max_side)
            for st in steps:
                if st[0] == "resize":
                    im = im.resize(tuple(st[1]), Image.LANCZOS if st[1][0] < im.width else Image.BICUBIC)
                elif st[0] == "invert":
                    im = ImageOps.invert(im)
                elif st[0] == "rot":
                    im = rotate_cw(im, st[1])
                elif st[0] == "deskew":
                    im = deskew_image(im, st[1])
            return im

        regions = [Region(role, label, sc, tuple(b)) for role, label, sc, b in pg.get("regions", [])]
        return Result(words, None, pg["rotation"], pg["skew"], self.fix_numbers, steps, pg["size"], loader, frame, regions, self.furniture, pg.get("layout", ""), self.figures, [Grid(xs, ys) for xs, ys in pg.get("grids", [])])

    # ---- public
    def __call__(self, img, page=None, cache=None):
        """OCR one image.  Returns a :class:`Result`, or a :class:`Document` for multi-page files (TIFF, GIF).

        ``page`` selects one frame (0-based) of a multi-page image.  ``cache=False`` skips the result cache
        for this call.  ``result.timing`` tells whether it came from the cache and how long it took."""
        t0, p0 = time.perf_counter(), self._passes
        if hasattr(img, "read") and not isinstance(img, Image.Image):
            img = img.read()
        use = self.cache if cache is None else bool(cache) and os.environ.get("PYOCR_CACHE", "1") != "0"
        key = self._key(img, page) if use else None
        pages = _cache.load(key) if key else None
        hit = pages is not None
        if hit:
            res = [self._restore(pg, img) for pg in pages]
        else:
            fr = frames(open_image(img))
            idx = [page] if page is not None else list(range(len(fr)))
            res = []
            for i in idx:
                r = self._page(fr[i])
                r.frame = i
                res.append(r)
            if key:
                _cache.save(key, [r._payload() for r in res])
        for r in res:
            r.timing = {"cached": hit, "seconds": round(time.perf_counter() - t0, 3), "passes": self._passes - p0}
        return res[0] if len(res) == 1 else Document(res)


_o = None
_engines = {}
_EXT = {"txt": "txt", "md": "md", "json": "json", "csv": "csv"}


def _render(r, k, faithful=False):
    return {"txt": lambda: r.text, "md": lambda: r.md(faithful=faithful), "json": lambda: r.json(indent=1), "csv": r.csv}[k]()


def _base_dir(img, inputs):
    """Folder that relative output paths are resolved against: the input folder, or the folder of the input file(s)."""
    if isinstance(img, (str, os.PathLike)):
        p = Path(os.fspath(img)).expanduser()
        if p.is_dir():
            return p.resolve()
        if p.exists():
            return p.resolve().parent
    files = [Path(os.fspath(i)).expanduser().resolve() for i in inputs if isinstance(i, (str, os.PathLike))]
    if files:
        return Path(os.path.commonpath([str(f.parent) for f in files]))
    return None  # in-memory images: fall back to the current directory


def _resolve_out(out, base) -> str | None:
    """``"./out"``, ``"out/"``, ``"./"`` ... are relative to the input's folder (not the current directory).
    Absolute paths and ``~`` paths are used as given.  A trailing slash still means "folder"."""
    if out is None:
        return None
    s = os.fspath(out)
    p = Path(s).expanduser()
    if not p.is_absolute() and base is not None:
        p = Path(os.path.normpath(base / p))
    return str(p) + ("/" if s.endswith(("/", "\\")) else "")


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


def _write(r, src, out, k, used, many, faithful=False):
    s = _render(r, k, faithful)
    p = _dest(src, out, k, used, many)
    if p is None:
        return s, []
    used.add(p)
    written = []
    if k == "csv" and len(r.tables) > 1:  # one file per table
        for i, t in enumerate(r.tables, 1):
            q = p.with_name(f"{p.stem}_table{i}.csv")
            ct = _csv_text(t)
            q.write_text(ct, encoding=_csv_encoding(ct))
            written.append(q)
    else:
        p.write_text(s, encoding=_csv_encoding(s) if k == "csv" else "utf-8")
        written.append(p)
    return s, written


def run(img, fmt="text", out=None, save=True, ocr=None, faithful=False, cache=None, lang=None, digits=None):
    """One-liner.

    img   a path, a folder, a glob (``"scans/*.png"``), a list of those, bytes, a PIL image or an array
    fmt   ``"text" | "md" | "json" | "csv"`` or a list of them
    out   folder or file to write to (default: next to the input).  Folders are created.
    faithful  Markdown that keeps your exact line breaks and characters (no re-flowing / escaping)
    lang  "ar" | "ur" | "sd" | "fa" for right-to-left Arabic-script documents (default: Latin / English)
    digits  "ascii" converts Arabic-Indic / Persian digits to 0-9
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
    out = _resolve_out(out, _base_dir(img, inputs))
    if ocr is not None:
        o = ocr
    elif lang is not None or digits is not None:
        key = (str(lang), digits or "keep")
        o = _engines.get(key) or _engines.setdefault(key, OCR(lang=lang or "en", digits=digits or "keep"))
    else:
        o = _o or OCR()
        _o = o
    used, results = set(), {}
    for src in inputs:
        r = o(src, cache=cache)
        outs = {}
        for k in keys:
            if save and isinstance(src, (str, os.PathLike)):
                outs[k], _ = _write(r, src, out, k, used, many, faithful)
            else:
                outs[k] = _render(r, k, faithful)
        results[str(src) if isinstance(src, (str, os.PathLike)) else f"image{len(results) + 1}"] = outs[keys[0]] if len(keys) == 1 else outs
    return next(iter(results.values())) if not many else results
