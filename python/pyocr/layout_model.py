"""Layout detection: page image -> typed regions (title, text, table, figure, ...)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from PIL import Image

from ._core import LayoutEngine

DOCLAYNET = ["Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header", "Picture", "Section-header", "Table", "Text", "Title"]
PUBLAYNET = ["text", "title", "list", "table", "figure"]
CDLA = ["text", "title", "figure", "figure_caption", "table", "table_caption", "header", "footer", "reference", "equation"]

# model label -> role used by the layout code
ROLES = {
    "doclaynet": {"Caption": "caption", "Footnote": "footnote", "Formula": "formula", "List-item": "list_item", "Page-footer": "page_footer",
                  "Page-header": "page_header", "Picture": "figure", "Section-header": "section_header", "Table": "table", "Text": "text", "Title": "title"},
    "publaynet": {"text": "text", "title": "section_header", "list": "list", "table": "table", "figure": "figure"},
    "cdla": {"text": "text", "title": "section_header", "figure": "figure", "figure_caption": "caption", "table": "table", "table_caption": "caption",
             "header": "page_header", "footer": "page_footer", "reference": "text", "equation": "formula"},
}
FAMILIES = {11: ("doclaynet", DOCLAYNET), 5: ("publaynet", PUBLAYNET), 10: ("cdla", CDLA)}


@dataclass
class Region:
    role: str
    label: str
    score: float
    box: tuple  # x0, y0, x1, y1 in page pixels


class Layout:
    """Wraps a ``.rten`` layout model (YOLOv8-DocLayNet, or PicoDet PubLayNet / CDLA); the family is detected from the file."""

    def __init__(self, path, conf=0.25):
        self.e = LayoutEngine(str(path))
        nc = self.e.num_classes()
        if nc not in FAMILIES:
            raise ValueError(f"unsupported layout model: {nc} classes (expected 11 DocLayNet, 5 PubLayNet or 10 CDLA)")
        self.name, self.labels = FAMILIES[nc]
        self.conf = conf
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        self.id = f"{self.name}:{h.hexdigest()[:10]}:{conf}"  # goes into the result-cache key

    def __call__(self, im: Image.Image) -> list:
        H, W = self.e.input_size()
        w, h = im.size
        if self.e.family() == "yolo":  # letterbox: keep the aspect ratio, pad with grey
            s = min(W / w, H / h)
            nw, nh = max(1, round(w * s)), max(1, round(h * s))
            canvas = Image.new("RGB", (W, H), (114, 114, 114))
            px, py = (W - nw) // 2, (H - nh) // 2
            canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
            raw = self.e.detect(canvas.tobytes(), self.conf, 0.5, True)
            boxes = [(c, sc, ((b[0] - px) / s, (b[1] - py) / s, (b[2] - px) / s, (b[3] - py) / s)) for c, sc, b in raw]
        else:  # PicoDet: plain resize to the model size
            raw = self.e.detect(im.resize((W, H), Image.BICUBIC).tobytes(), self.conf, 0.5, True)
            boxes = [(c, sc, (b[0] * w / W, b[1] * h / H, b[2] * w / W, b[3] * h / H)) for c, sc, b in raw]
        out = []
        roles = ROLES[self.name]
        for c, sc, b in boxes:
            x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
            if x1 - x0 >= 4 and y1 - y0 >= 4:
                label = self.labels[c]
                out.append(Region(roles[label], label, round(float(sc), 3), (round(x0), round(y0), round(x1), round(y1))))
        return sorted(out, key=lambda r: (r.box[1], r.box[0]))
