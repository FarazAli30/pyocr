# pyocr

Rust ([ocrs](https://github.com/robertknight/ocrs)) image OCR for Python. Latin alphabet.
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
ocr("scan.png", save=False)              # nothing written
```

CLI: `pyocr scan.png -f md` · `pyocr "scans/*.jpg" -f md,csv -o out/` · `pyocr scan.png -d boxes.png`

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
* Bullet inference needs 2+ lines; a single indented line stays a paragraph. Bold detection assumes dark text on light.
* Latin alphabet only; no handwriting; no per-word confidence from the engine.
