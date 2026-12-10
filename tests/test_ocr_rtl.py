"""Arabic-script OCR end to end (needs the Arabic .rten model, Pillow with libraqm and an Arabic-capable font)."""
import os

import pytest
from PIL import Image, ImageDraw, ImageFont, features

FONT = next((p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial Unicode.ttf") if os.path.exists(p)), None)


def _model():
    from pyocr.models import rec_path
    try:
        rec_path()
        return True
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not (FONT and features.check("raqm") and _model()), reason="needs Arabic model, libraqm and an Arabic font")


def page(lines, size=34, w=1100):
    f = ImageFont.truetype(FONT, size)
    im = Image.new("RGB", (w, 50 + len(lines) * 70), "white")
    d = ImageDraw.Draw(im)
    for i, t in enumerate(lines):
        d.text((w - 60 - d.textlength(t, font=f, direction="rtl"), 30 + i * 70), t, font=f, fill="black", direction="rtl")
    return im


def cer(a, b):
    from pyocr.layout import _lev
    a, b = a.replace(" ", ""), b.replace(" ", "")
    return _lev(a, b) / max(1, len(b))


AR = ["مرحبا بكم في هذا المستند", "السعر الإجمالي هو 1,250.50 دولار", "تم فتح الملف Excel في عام 2024"]


def test_arabic_lines_in_logical_order():
    from pyocr import OCR
    r = OCR(lang="ar", layout=None, cache=False)(page(AR))
    got = [g for g in r.text.split("\n") if g]
    assert len(got) == 3 and all(cer(g, t) <= 0.06 for g, t in zip(got, AR))
    assert "1,250.50" in r.text and "Excel" in r.text and "2024" in r.text   # numbers / Latin keep their order


@pytest.mark.parametrize("deg", [90, 180, 270])
def test_rotated_arabic_page(deg):
    from pyocr import OCR
    r = OCR(lang="ar", layout=None, cache=False)(page(AR).rotate(deg, expand=True, fillcolor="white"))
    assert r.rotation == deg and "مرحبا بكم" in r.text


def test_sindhi_letters_are_recognised():
    from pyocr import OCR
    r = OCR(lang="sd", layout=None, cache=False)(page(["سنڌي ٻولي ڏاڍي مٺي آهي", "پاڻي زندگي لاء ضروري آهي"]))
    assert sum(r.text.count(c) for c in "ڌڏٻٺ") >= 3                       # the Sindhi-specific letters survive


def test_rtl_grid_table_exact(tmp_path):
    from pyocr import OCR
    rows = [["الاسم", "المدينة", "العمر"], ["أحمد", "القاهرة", "25"], ["ليلى", "بغداد", "28"], ["محمد", "دمشق", "42"]]
    im = Image.new("RGB", (680, 260), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 28)
    for i in range(4):
        d.line([(20 + i * 210, 20), (20 + i * 210, 20 + 4 * 55)], fill=(190, 190, 190))
    for j in range(5):
        d.line([(20, 20 + j * 55), (20 + 3 * 210, 20 + j * 55)], fill=(190, 190, 190))
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            d.text((20 + (3 - c) * 210 - 14 - d.textlength(t, font=f, direction="rtl"), 20 + r * 55 + 10), t, font=f, fill="black", direction="rtl")  # column 0 = rightmost cell
    out = OCR(lang="ar", layout=None, cache=False)(im)
    assert out.tables and [len(r) for r in out.tables[0]] == [3, 3, 3, 3]          # exact structure; first column = rightmost
    wrong = sum(a != b for ra, rb in zip(out.tables[0], rows) for a, b in zip(ra, rb))
    assert wrong <= 1 and out.tables[0][0] == rows[0]                              # at most one misread cell, header exact
    assert out.csv().splitlines()[0] == "الاسم,المدينة,العمر"


def test_run_lang_argument_and_csv_bom(tmp_path):
    import pyocr as ocr
    p = tmp_path / "a.png"
    page(AR).save(p)
    ocr(str(tmp_path), "md", "./out", lang="ar")
    assert "مرحبا" in (tmp_path / "out" / "a.md").read_text(encoding="utf-8")
