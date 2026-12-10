#!/usr/bin/env python
"""Build the BASE Arabic-script model: download the public PP-OCRv5 Arabic mobile recogniser (ONNX) and convert it to .rten.

    pip install rten-convert onnx
    python scripts/convert_arabic_model.py [--out ~/.cache/pyocr/arabic_rec_v5.rten]

The model shipped with pyocr is this one, fine-tuned for Sindhi / Urdu / mixed Latin text (scripts/finetune/).  The base model
is a fine fallback for Arabic, but it does not know the Sindhi-specific letters.  Source: GreatV/oar-ocr release v0.3.0
(PaddleOCR PP-OCRv5, Apache-2.0)."""
import argparse
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

URL = "https://github.com/GreatV/oar-ocr/releases/download/v0.3.0/arabic_pp-ocrv5_mobile_rec.onnx"


def main():
    default = Path(os.environ.get("PYOCR_HOME") or Path.home() / ".cache" / "pyocr") / "arabic_rec_v5.rten"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(default))
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        onnx = Path(d) / "model.onnx"
        print("downloading", URL)
        with urllib.request.urlopen(URL, timeout=120) as r, open(onnx, "wb") as f:
            f.write(r.read())
        print("converting with rten-convert ...")
        subprocess.run([sys.executable, "-m", "rten_convert", str(onnx), str(out)], check=True)
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
