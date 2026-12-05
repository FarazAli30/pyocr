"""End-to-end tests (need the OCR models: downloaded on first use)."""
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from pyocr import OCR, Document
import pyocr as ocr


def font(n):
    return ImageFont.load_default(n)


def page(rows=True):
    im = Image.new("RGB", (900, 560), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 30), "Sales Summary", font=font(54), fill="black")
    d.text((40, 120), "Invoice paid by the customer last week", font=font(30), fill="black")
    if rows:
        for r, row in enumerate([["Region", "Units", "Price"], ["North", "120", "$4,500"], ["South", "95", ""], ["East", "143", "$5,225"]]):
            for x, c in zip((40, 360, 620), row):
                d.text((x, 220 + r * 60), c, font=font(30), fill="black")
    return im


@pytest.fixture(scope="module")
def eng():
    return OCR()


def test_basic_structure(eng):
    r = eng(page())
    md = r.md()
    assert "Sales Summary" in md
    assert len(r.tables) == 1
    assert r.tables[0][0] == ["Region", "Units", "Price"]
    assert r.tables[0][2][2] == ""           # empty cell stays in its column
    assert md.index("Sales Summary") < md.index("| Region")   # table is in reading order, not appended at the end
    assert r.csv().splitlines()[0] == "Region,Units,Price"


@pytest.mark.parametrize("deg", [90, 180, 270])
def test_rotated_pages(eng, deg):
    r = eng(page().rotate(deg, expand=True, fillcolor="white"))
    assert r.rotation == deg   # PIL rotates counter-clockwise; we turn it back clockwise
    assert "Sales Summary" in r.text and len(r.tables) == 1


def test_tilted_page(eng):
    r = eng(page().rotate(5, expand=True, fillcolor="white"))
    assert abs(r.skew + 5) < 1.0
    assert "sales summary" in r.text.lower() and len(r.tables) == 1


def test_transparent_png_text_is_not_lost(eng):
    t = Image.new("RGBA", (900, 200), (0, 0, 0, 0))
    ImageDraw.Draw(t).text((30, 60), "Transparent Logo Text", font=font(60), fill=(0, 0, 0, 255))
    assert "Transparent" in eng(t).text


def test_dark_mode(eng):
    from PIL import ImageOps
    assert "sales summary" in eng(ImageOps.invert(page())).text.lower()


@pytest.mark.parametrize("make", [lambda im: np.asarray(im), lambda im: np.asarray(im.convert("L")), lambda im: im.convert("P"), lambda im: im.convert("CMYK")])
def test_input_kinds(eng, make):
    assert "Sales Summary" in eng(make(page())).text


def test_blank_and_tiny(eng):
    assert eng(Image.new("RGB", (800, 600), "white")).text == ""
    assert eng(Image.new("RGB", (10, 10), "white")).md() == ""


def test_multipage_tiff(eng, tmp_path):
    p = tmp_path / "m.tif"
    page().save(p, save_all=True, append_images=[page(False)])
    d = eng(p)
    assert isinstance(d, Document) and len(d) == 2
    assert d.text.lower().count("sales summary") == 2


def test_run_creates_folders_and_writes_all_formats(tmp_path):
    src = tmp_path / "scan.png"
    page().save(src)
    ocr(src, ["md", "csv", "json", "text"], tmp_path / "new" / "dir/")
    assert sorted(p.name for p in (tmp_path / "new" / "dir").iterdir()) == ["scan.csv", "scan.json", "scan.md", "scan.txt"]
    res = ocr(tmp_path, "md", tmp_path / "batch", save=True)   # folder -> {path: text}
    assert isinstance(res, dict) or "Sales" in res
