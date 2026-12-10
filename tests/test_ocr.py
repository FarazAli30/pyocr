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


def test_cache_hit_is_identical_and_skips_the_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("PYOCR_HOME", str(tmp_path / "home"))
    import shutil, pathlib
    for n in ("text-detection.rten", "text-recognition.rten"):  # reuse the already downloaded models
        src = pathlib.Path.home() / ".cache" / "pyocr" / n
        (tmp_path / "home").mkdir(exist_ok=True)
        shutil.copy(src, tmp_path / "home" / n)
    o = OCR()
    p = tmp_path / "a.png"
    page().rotate(3, expand=True, fillcolor="white").save(p)
    r1, r2 = o(p), o(p)
    assert not r1.timing["cached"] and r2.timing["cached"] and r2.timing["passes"] == 0
    assert (r1.text, r1.md(), r1.csv(), r1.json()) == (r2.text, r2.md(), r2.csv(), r2.json())
    assert r2.draw().size == r1.draw().size                      # page image can be rebuilt from the cache
    shutil.copy(p, tmp_path / "renamed.png")
    assert o(tmp_path / "renamed.png").timing["cached"]          # keyed by content, not by name
    im = Image.open(p).convert("RGB"); im.putpixel((0, 0), (1, 2, 3)); im.save(tmp_path / "edited.png")
    assert not o(tmp_path / "edited.png").timing["cached"]       # changed pixels -> recompute
    assert not o(p, cache=False).timing["cached"]
    assert ocr.cache_clear() >= 2


def test_faithful_markdown_keeps_line_breaks(eng):
    r = eng(page())
    assert "Invoice paid" in r.md(faithful=True)
    from PIL import Image as I
    wrapped = I.new("RGB", (900, 300), "white"); d = ImageDraw.Draw(wrapped)
    for i, l in enumerate(["The first line of a wrapped paragraph that goes", "on to a second line that runs long as well", "and ends here."]):
        d.text((30, 30 + i * 50), l, font=font(30), fill="black")
    r = eng(wrapped)
    assert len(r.md(faithful=True).splitlines()) == len(r.text.splitlines())


def _layout_installed():
    from pyocr.models import layout_path
    try:
        return layout_path("auto") is not None
    except Exception:
        return False


needs_layout = pytest.mark.skipif(not _layout_installed(), reason="no layout .rten model in the model folder")


@needs_layout
def test_layout_model_runs_and_is_cached(tmp_path, monkeypatch):
    o = OCR(cache=True)
    assert o.layout is not None
    p = tmp_path / "p.png"
    page().save(p)
    monkeypatch.setenv("PYOCR_HOME", str(tmp_path))     # fresh cache; models are found via the copies below
    r1, r2 = o(p), o(p)
    assert r1.regions and r1.layout.startswith(("doclaynet", "publaynet", "cdla"))
    assert r2.timing["cached"]
    assert [(g.role, g.box) for g in r1.regions] == [(g.role, g.box) for g in r2.regions]
    assert r1.md() == r2.md() and r1.json() == r2.json()


@needs_layout
def test_layout_off_matches_rule_based(eng):
    r = OCR(layout=None)(page())
    assert r.layout == "" and not r.regions and "Sales Summary" in r.text


def test_sqlite_cache_roundtrip_and_prune(tmp_path, monkeypatch):
    from pyocr import cache
    monkeypatch.setenv("PYOCR_HOME", str(tmp_path))
    assert cache.load("k" * 64) is None
    for i in range(30):
        cache.save(f"{i:064x}", [{"i": i, "pad": "x" * 2000}])
    assert cache.load(f"{7:064x}")[0]["i"] == 7 and cache.info()["entries"] == 30
    monkeypatch.setenv("PYOCR_CACHE_MAX_MB", "0.00005")
    con = cache._connect(); cache._prune(con); con.close()
    assert cache.info()["entries"] < 30
    (tmp_path / cache.DB_NAME).write_bytes(b"garbage")          # corrupt file is set aside, not fatal
    assert cache.load("a" * 64) is None
    cache.save("a" * 64, [{"ok": 1}])
    assert cache.load("a" * 64) == [{"ok": 1}]


# ---------------------------------------------------------------- output paths and CSV encoding
def test_relative_out_is_resolved_against_the_input_folder(tmp_path, monkeypatch):
    from pyocr.ocr import _base_dir, _resolve_out
    folder = tmp_path / "excle"
    folder.mkdir()
    img = folder / "a.png"
    page().save(img)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)                                    # the process is NOT in the input folder
    assert _base_dir(str(folder), [img]) == folder.resolve()        # folder input -> that folder
    assert _base_dir(str(img), [img]) == folder.resolve()           # file input   -> its folder
    assert _resolve_out("./out", folder) == str(folder / "out")
    assert _resolve_out("./", folder) == str(folder) + "/"
    assert _resolve_out("out/", folder).endswith("/")
    assert _resolve_out(str(tmp_path / "abs"), folder) == str(tmp_path / "abs")      # absolute is untouched
    ocr(str(folder), "csv", "./out")
    assert (folder / "out" / "a.csv").exists() and list(elsewhere.iterdir()) == []
    ocr(str(img), "md", "./")
    assert (folder / "a.md").exists()
    ocr(str(img), "text", "deep/er")
    assert (folder / "deep" / "er" / "a.txt").exists()


def test_csv_has_no_bom_unless_the_text_needs_it(tmp_path):
    from pyocr.ocr import _csv_encoding
    assert _csv_encoding("a,b\n1,2\n") == "utf-8"
    assert _csv_encoding("a,b\n€1,\u0627\u0644\n") == "utf-8-sig"
    img = tmp_path / "t.png"
    page().save(img)
    ocr(img, "csv")
    assert not (tmp_path / "t.csv").read_bytes().startswith(b"\xef\xbb\xbf")
