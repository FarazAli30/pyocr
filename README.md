# pyocr

Rust ([ocrs](https://github.com/robertknight/ocrs) + [rten](https://github.com/robertknight/rten)) image OCR for Python. Latin alphabet, plus Arabic / Urdu / Sindhi (right-to-left).
Structured output in **reading order**: headings, paragraphs, lists, **tables (Markdown + CSV)**, key-values, entities.

```python
import pyocr as ocr
ocr("scan.png")                          # text  -> scan.txt
ocr("scan.jpg", "md")                    # Markdown -> scan.md   (headings, lists, pipe tables in place)
ocr("scan.png", "csv")                   # tables -> scan.csv   (scan_table1.csv, scan_table2.csv ... if several)
ocr("scan.webp", "json", "out/")         # folders are created
ocr("scan.png", ["md", "csv", "json"])   # several formats at once
ocr("scans/")                            # every image in a folder  -> {path: text}
ocr("scans/*.png", "md", "out/")         # globs and lists work too
ocr("scan.png", "md", faithful=True)     # Markdown with your exact line breaks / characters (see below)
ocr("scan.png", save=False)              # nothing written
```

CLI: `pyocr scan.png -f md --faithful` · `pyocr "scans/*.jpg" -f md,csv -o out/` · `pyocr scan.png -d boxes.png`

Advanced:

```python
r = ocr.OCR(auto_rotate=True, deskew=True, fix_numbers=True)("scan.png")
r.text  r.md()  r.csv()  r.json()  r.tables  r.kv  r.entities  r.elements
r.rotation   # 0/90/180/270: clockwise turn applied to make the page upright
r.skew       # degrees of tilt that were straightened
r.im         # the page as OCR saw it; every box (r.words, r.json()) is in *its* pixel coordinates
r.corrections  # every number the table repair changed (e.g. "$38.500" -> "$38,500")
r.draw("o.png")
```

### Markdown: structured vs faithful

`r.md()` is *structured* Markdown: `#` headings, `- ` lists, `|` tables, and wrapped lines re-joined into one paragraph.
So the raw `.md` text is not character-for-character the same as `r.text` (the content is). If you want the same line
breaks as `r.text`, use `r.md(faithful=True)` / `ocr(img, "md", faithful=True)` / `pyocr img -f md --faithful`:
only headings, lists and tables get Markdown markers; nothing is re-flowed or escaped.

### Languages: Arabic, Urdu, Sindhi (right-to-left)

```python
ocr("scan.png", "md", lang="ar")                 # Arabic     (also "ur" Urdu, "sd" Sindhi, "fa" Persian: experimental)
ocr("scans/", "csv", "./out", lang="sd", digits="ascii")
r = ocr.OCR(lang="ur")("page.jpg")               # Result: .text .md() .csv() .json() as usual
```
CLI: `pyocr scan.png -f md --lang ar` (`--digits ascii` turns Arabic-Indic / Persian digits into 0-9). A list such as `lang=["ar", "en"]` works too.

One ~8 MB `.rten` model reads all of them (the PP-OCRv5 Arabic recogniser, fine-tuned for Sindhi / Urdu / Latin-in-Arabic; recipe in
`scripts/finetune`). Put `arabic_rec_v5.rten` in the model folder (`~/.cache/pyocr`), or pass `OCR(lang="ar", rec_model="/path/model.rten")`.
`python scripts/convert_arabic_model.py` rebuilds the *base* model from the public ONNX (no Sindhi tuning).

What "right-to-left support" means here: the model reads characters in visual order, so every word is converted to **logical order**
(numbers, Latin words, `INV-2024-0042`, emails and `1,250.50` keep their left-to-right order); words in a line, lines in a column and
**columns on the page are read right to left**; tables get the **first column on the right** (CSV and Markdown follow reading order);
paragraphs re-wrap against the left margin; Urdu / Sindhi letters the model confuses with Arabic ones (`ك ي ه` vs `ک ی ہ`, `ڪ`) are normalised per language;
orientation (90/180/270), tilt, dark pages, grids, caching and the layout model work as for Latin text. CSV files get a BOM only when they contain non-ASCII text (Excel needs it).

Measured on **sentences rendered in fonts** (never on real scans, so treat as optimistic; CER = character error rate, lower is better):

| | original model | shipped model |
|---|---|---|
| Arabic (Naskh / Sans) | 0.000 | **0.000** |
| Arabic + English words, codes, numbers | 0.006 | **0.000** |
| Urdu, Naskh-style fonts | 0.158 | **0.011** |
| Sindhi, Naskh / Sans fonts | 0.159 / 0.099 | **0.035 / 0.023** |
| Sindhi, a font the model never saw | 0.292 | **0.062** |
| Sindhi, highly calligraphic (Amiri) | 0.400 | **0.188** |
| **Urdu in Nastaliq** (the usual newspaper / book style) | ~0.4 | **~0.4: not supported** |

Limits worth knowing: Nastaliq Urdu is poorly recognised; calligraphic Arabic faces are worse than the clean ones; handwriting is not supported; the
bidi handling covers the cases that matter for OCR lines (not full UAX #9: nested embeddings, explicit marks); Hebrew is not supported; Persian
uses the same model but has not been evaluated; the sentences used for the Sindhi / Urdu tests were written by the maintainers of this repo, not
by native editors, and real scanned Sindhi has not been tested.  Markdown has no text-direction syntax: `<div dir="rtl">` is not added (most viewers pick the direction from the first strong letter).

### Layout model (optional, recommended): route regions by class

With a layout model, pyocr first asks *"what is on this page?"* and then formats each region by its class, instead of
guessing from text coordinates alone:

| Region | Output |
|---|---|
| Title / Section-header | `#` / `##` / `###` (title, then by text height) |
| List-item | `- item` (wrapped lines joined) |
| Table | only the words **inside the table box** go to the column parser, so prose can never merge into table columns; a title inside the box becomes an italic caption; wrapped cells are re-joined |
| Text / Caption / Footnote | clean paragraphs (soft wraps re-joined, hard breaks kept); captions in *italics* |
| Page-header / Page-footer | `<!-- page-header: ... -->` HTML comments (or stripped / kept: `furniture="comment" | "strip" | "keep"`), so they never break the reading order |
| Picture | `<!-- figure -->` + the text inside it as a blockquote (`figures="skip"` for the marker only) |

Reading order is computed over the regions, so multi-column pages read column by column. Words are matched to regions by
overlap (a box that clips one word cannot tear a line apart); anything no region covers still goes through the rule-based
path, so nothing is dropped. The layout runs on `r.im` (the upright, de-skewed page), and the regions are in `r.regions`
and `r.json()`.

**Models** (`.rten`, run by the same Rust engine, no extra dependency): `yolov8n-doclaynet.rten` (12 MB, 11 classes: **best,
default**), `layout_publaynet.rten` (7 MB, 5 classes), `layout_cdla.rten` (7 MB, 10 classes). The family is detected from the
file. Put the file in the model folder (`~/.cache/pyocr`, or `$PYOCR_HOME`) and `layout="auto"` finds it; or pass
`OCR(layout="/path/model.rten")` / `layout="publaynet"` / `pyocr img --layout cdla`; `layout=None` (`--layout none`) turns it off.
For auto-download, host the file (e.g. a GitHub release) and put its URL in `models.LAYOUT[...]["urls"]` (or `PYOCR_LAYOUT_URL`); the SHA-256 is verified.
*Licence note:* YOLOv8 weights are AGPL-3.0 (Ultralytics); the PicoDet models are Apache-2.0. Check what that means for how you distribute them.

### Cache: the same image is instant the second time

Results are cached by the image's *content* (SHA-256 of the file) in one SQLite database (`~/.cache/pyocr/cache.sqlite3`),
so an unchanged image is answered in milliseconds without running any model, even if you rename or move it. Change a single
pixel, or change `auto_rotate` / `deskew` / `max_side` / the layout model, and it is recomputed. What is stored is the
recognised words + layout regions (~5 KB per dense page, zlib-compressed), not the final text: text, Markdown, CSV and JSON
are rebuilt from them, so output is identical to a fresh run, every output format shares one entry, and future layout
improvements apply to old entries. One file (not one per image) keeps tens of thousands of entries cheap; it is
pruned least-recently-used above `PYOCR_CACHE_MAX_MB` (default 256), safe for several processes, and a corrupt file is set aside.

```python
r = ocr.OCR()("scan.png"); r.timing      # {'cached': False, 'seconds': 6.0, 'passes': 4}
r = ocr.OCR()("scan.png"); r.timing      # {'cached': True,  'seconds': 0.002, 'passes': 0}
ocr("scan.png", cache=False)             # skip the cache for one call      (CLI: --no-cache)
ocr.cache_info(); ocr.cache_clear()      # {'entries':..,'bytes':..}; delete everything (CLI: --clear-cache)
```
`PYOCR_CACHE=0` disables it globally.

**First run slow?** Dense pages (hundreds of words) take seconds even on a desktop: that is the recognition model. `r.timing["passes"]`
is the number of neural-network passes (1 for an upright page; extra ones for rotation, tilt, dark pages). For clean upright
scans, `OCR(auto_rotate=False, deskew=False)` runs a single pass. Repeat runs are free (cache).

Multi-page TIFF / animated GIF give a `Document` (`len(doc)`, `doc[0]`, same `.text/.md()/.csv()/.json()`).
Accepts paths, bytes, file objects, PIL images and numpy arrays (RGB order) in any mode (RGBA, palette, 16-bit, CMYK ...).

## What it handles

| Problem | Handling |
|---|---|
| Sideways / upside-down pages | tries 90/180/270 only when the result looks like garbage, keeps the best (`rotation`) |
| Tilted scans & photos | measures the tilt from text baselines (pixel profile fallback) and straightens (`skew`) |
| Transparent PNGs, dark mode, 16-bit, CMYK, EXIF | alpha flattened onto a background that keeps the text visible; light-on-dark pages are inverted if that reads better |
| Big screenshots / photos | text height is measured and normalised to ~14 px (the size the recogniser is most accurate at) |
| Tables | column detection by whitespace channels; **empty cells keep their column**; glued cells are split; 2-column *prose* is not mistaken for a table |
| Reading order | multi-column pages are read column by column (XY-cut); tables stay where they are in the page |
| Markdown | `#` headings (size or bold), lists (bullet glyphs the model drops are inferred from indentation), hard line breaks kept, soft-wrapped lines re-joined, hyphenation repaired, characters escaped |
| `38.500` instead of `38,500` | repaired in table columns that use thousands separators (logged in `corrections`; disable with `fix_numbers=False`) |

Models download to `~/.cache/pyocr` on first use (override: `PYOCR_HOME`; offline: copy the two `.rten` files there). See NOTICE.md.
Termux / Pydroid: install the `cp313-abi3-linux_aarch64.whl` (match your Python) from GitHub Releases or the workflow artifact.
Dev: `pip install maturin pytest && maturin develop --release && pytest`

## Known limits

* Bordered tables are found by *text alignment*, not by ruling lines: columns closer than ~0.8 line-heights merge.
* Long-text cells in a 2-3 column table can be mistaken for two-column prose (the table is then emitted as text).
* The layout model is a detector: it can miss a heading or one list item (those lines fall back to the rule-based path) and it sees only what a 640 px thumbnail of the page shows.
* Bullet inference needs 2+ lines; a single indented line stays a paragraph. Bold detection assumes dark text on light.
* Latin alphabet by default (Arabic / Urdu / Sindhi with `lang=`); no handwriting; no per-word confidence from the engine.
