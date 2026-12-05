# pyocr
Rust (ocrs) image OCR for Python. Detection + recognition (Latin alphabet) with structured output: words, lines, paragraphs, tables, key-values, entities.
```
pip install pyocr
pyocr scan.png -f json -d boxes.png
```
```python
from pyocr import OCR
r=OCR()("scan.png")
r.text; r.tables; r.kv; r.entities; r.json(); r.md(); r.draw("out.png")
```
Models download to `~/.cache/pyocr` (override: `PYOCR_HOME`).
Dev: `pip install maturin && maturin develop --release`
Termux / Pydroid: `pip install` the `...-linux_aarch64.whl` / `linux_armv7l.whl` from GitHub Releases.
