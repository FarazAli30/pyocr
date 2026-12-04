# pyocr

Rust (`ocrs`) image OCR for Python. Detection + recognition (Latin alphabet) with structured output: words, lines, paragraphs, tables, key-values, and entities.

```bash
pip install pyocr
pyocr scan.png -f json -d boxes.png
```

```python
from pyocr import OCR

result = OCR()("scan.png")
print(result.text)
print(result.tables)
print(result.json())
result.draw("out.png")
```

Models download to `~/.cache/pyocr` (override with `PYOCR_HOME`).

## Build from source

A normal native build produces and packages the platform-specific `_core` shared library (`.so` on Linux/Android, `.dylib` on macOS, `.pyd` on Windows):

```bash
python -m pip install --upgrade pip maturin
maturin build --release --out dist
python -m pip install dist/pyocr-*.whl
python -c 'import pyocr._core; print(pyocr._core.__file__)'
```

For development, use `maturin develop --release` inside an activated virtual environment. The CI workflow builds wheels and installs them before running the test suite.

## Android

Android Python environments do not share one binary ABI. A `.so` built for Termux is not interchangeable with one for Pydroid 3, and desktop Linux wheels do not run on Android. Build on the target environment whenever possible, using that environment's Python interpreter and architecture.

### Termux

In Termux, install the compiler and Python build tools, then build/install natively:

```bash
pkg update
pkg install python rust clang make
python -m pip install --upgrade pip maturin
python -m pip install .
python -c 'import pyocr._core; print(pyocr._core.__file__)'
```

This builds the extension for the active Termux Python/Android ABI. If compilation fails because the Rust dependencies need an unavailable native library or toolchain feature, the error must be resolved for that Termux release; a Linux wheel cannot be substituted.

### Pydroid 3

Pydroid 3 must have a Rust/NDK-compatible build environment and the matching Python headers/configuration for its exact Python version, architecture, and ABI. If those are available, build using Pydroid's own interpreter, not Termux's:

```bash
python -m pip install --upgrade pip maturin
python -m maturin build --release --interpreter "$(command -v python)" --out dist
```

Then install the resulting wheel in the same Pydroid environment. Pydroid installations commonly do not provide the native Rust/NDK toolchain and development headers required for this build; in that case, this project cannot produce a compatible Pydroid `.so` from inside the app. A Termux or desktop-built `.so` will not fix that ABI mismatch. The resulting wheel must also match Pydroid's ABI, and package dependencies such as NumPy and Pillow must be installed for that same environment.
