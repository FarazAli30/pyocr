# pyocr
Rust (ocrs) image OCR for Python. Latin alphabet. Structured output: words, lines, paragraphs, tables, key-values, entities.
```python
import pyocr as ocr
ocr("scan.png")                 # text, saved to scan.txt
ocr("scan.jpg","md")            # markdown, saved to scan.md
ocr("scan.webp","json","out/")  # json saved in out/ (or a file path)
ocr("scan.png",save=False)      # no file written
```
Formats: text, md, json. Any image Pillow opens (png, jpg, webp, bmp, tiff, gif).
Advanced: `r=ocr.OCR()("scan.png"); r.text r.tables r.kv r.entities r.json() r.md() r.draw("o.png")`
CLI: `pyocr scan.png -f json -d boxes.png`
Models download to `~/.cache/pyocr` on first use (override: `PYOCR_HOME`). See NOTICE.md.
Termux / Pydroid: install the `cp313-abi3-linux_aarch64.whl` (match your Python) from GitHub Releases or the workflow artifact.
Dev: `pip install maturin && maturin develop --release`
