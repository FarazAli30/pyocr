"""Pixel-level grid detection (no model needed)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pyocr.grid import find_grids


def excel_like(w=700, h=330, ribbon=True, line=(217, 217, 217)):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(14)
    if ribbon:  # coloured title bar + toolbar with separators: lots of edges that are NOT table lines
        d.rectangle([0, 0, w, 30], fill=(33, 115, 70))
        d.rectangle([0, 30, w, 70], fill=(243, 243, 243))
        for x in range(30, w, 90):
            d.line([(x, 35), (x, 65)], fill=(180, 180, 180))
            d.text((x + 8, 42), "Menu", font=f, fill="black")
        d.line([(0, 100), (w, 100)], fill=(200, 200, 200))
    top = 130
    xs = [25, 125, 225, 325, 425, 525]
    ys = [top + 20 * i for i in range(10)]
    for x in xs:
        d.line([(x, top), (x, ys[-1])], fill=line)
    for y in ys:
        d.line([(25, y), (xs[-1], y)], fill=line)
    for r in range(9):
        d.text((30, ys[r] + 2), f"cell {r}", font=f, fill="black")
    return im, xs, ys


def test_finds_faint_gridlines_and_ignores_toolbar():
    im, xs, ys = excel_like()
    (g,) = find_grids(im)
    assert [round(x) for x in g.xs] == xs
    assert [round(y) for y in g.ys] == ys          # no toolbar rows leak in
    assert g.box == (xs[0], ys[0], xs[-1], ys[-1])


def test_survives_jpeg_noise():
    import io
    im, xs, ys = excel_like()
    b = io.BytesIO(); im.save(b, "JPEG", quality=35); b.seek(0)
    (g,) = find_grids(Image.open(b).convert("RGB"))
    assert len(g.xs) == len(xs) and len(g.ys) == len(ys)


def test_plain_text_page_and_photo_have_no_grid():
    im = Image.new("RGB", (800, 600), "white")
    d = ImageDraw.Draw(im)
    for i in range(20):
        d.text((40, 30 + i * 25), "just some ordinary paragraph text here " * 2, font=ImageFont.load_default(16), fill="black")
    assert find_grids(im) == []
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (400, 600, 3), dtype=np.uint8))
    assert find_grids(noise) == []
