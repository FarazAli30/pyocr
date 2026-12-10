"""Arabic-script line recogniser (PP-OCRv5 Arabic mobile as ``.rten``): crops -> words with boxes, in logical order."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from PIL import Image

from ._core import RecEngine
from .bidi import visual_to_logical
from .langs import Lang, to_ascii_digits
from .layout import Word

DICT = Path(__file__).parent / "data" / "arabic_dict.txt"


class Recognizer:
    def __init__(self, path, dict_path=None):
        self.e = RecEngine(str(path))
        self.H = self.e.height()
        lines = [l.rstrip("\n") for l in open(dict_path or DICT, encoding="utf-8")]
        self.chars = ["<blank>"] + lines + [" "]  # PaddleOCR CTC convention: blank, dictionary, space
        if len(self.chars) != self.e.num_classes():
            raise ValueError(f"dictionary has {len(self.chars)} classes but the model outputs {self.e.num_classes()}")
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        self.id = h.hexdigest()[:10]

    def words(self, crop: Image.Image, x0: int, y0: int, y1: int, lang: Lang, digits: str = "keep", blobs=None):
        """Recognise one text segment.  ``crop`` is cut from the page at (x0, y0).  Returns ([Word], [char probabilities]).

        The model reads characters left to right as they appear; for RTL text each word is converted to reading order.
        ``blobs``: (x0, x1) of the detector's word boxes in this crop, left to right.  When their number equals the number of
        recognised words they give the exact word extents; otherwise the extents are estimated from the CTC time-steps
        (a character is emitted near its glyph centre, so those are stretched until neighbouring words touch)."""
        w, h = crop.size
        scale = self.H / h
        nw = min(6000, max(16, round(w * scale)))
        decoded, steps = self.e.recognize(crop.resize((nw, self.H), Image.BICUBIC).tobytes(), nw, True)
        if not decoded:
            return [], []
        stride = nw / steps / (nw / w)  # page pixels per CTC time-step
        groups, cur = [], []
        for cls, t, prob in decoded:
            if self.chars[cls] == " ":
                if cur:
                    groups.append(cur)
                cur = []
            else:
                cur.append((self.chars[cls], t, prob))
        if cur:
            groups.append(cur)
        if not groups:
            return [], []
        out, probs, spans = [], [], []
        for g in groups:
            visual = "".join(c for c, _, _ in g)
            text = visual_to_logical(visual) if lang.rtl else visual
            if lang.normalise:
                text = "".join(lang.normalise.get(c, c) for c in text)
            text = re.sub(r"(?<=[0-9])،(?=[0-9])", ",", text)  # an Arabic comma between ASCII digits is a thousands separator
            if digits == "ascii":
                text = to_ascii_digits(text)
            out.append(text)
            spans.append([x0 + max(0.0, (g[0][1] - 0.5) * stride), x0 + min(float(w), (g[-1][1] + 1.5) * stride)])
            probs += [p for _, _, p in g]
        if blobs and len(blobs) == len(out):
            spans = [[float(a), float(b)] for a, b in blobs]
        else:  # stretch the estimates: the outer words to the crop's blob span, neighbours to their mid-point
            lo, hi = (min(a for a, _ in blobs), max(b for _, b in blobs)) if blobs else (spans[0][0], spans[-1][1])
            spans[0][0], spans[-1][1] = min(spans[0][0], lo), max(spans[-1][1], hi)
            for a, b in zip(spans, spans[1:]):
                mid = (a[1] + b[0]) / 2
                a[1], b[0] = max(a[1], min(mid, b[0])), min(b[0], max(mid, a[1]))
        words = [Word(t, (round(a), y0, max(round(b), round(a) + 2), y1), rtl=lang.rtl) for t, (a, b) in zip(out, spans)]
        return words, probs
