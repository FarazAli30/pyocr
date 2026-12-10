import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

U = "https://ocrs-models.s3-accelerate.amazonaws.com/"
F = "https://raw.githubusercontent.com/artcraft-android/pdfcraft-android/main/assets/models/"
M = {
    "text-detection.rten": "f15cfb56bd02c4bf478a20343986504a1f01e1665c2b3a0ad66340f054b1b5ca",
    "text-recognition.rten": "e484866d4cce403175bd8d00b128feb08ab42e208de30e42cd9889d8f1735a6e",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url, dest, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r, open(dest, "wb") as f:  # urlretrieve has no timeout
        shutil.copyfileobj(r, f)


def paths():
    """Return the two model paths, downloading (and SHA-256 verifying) them on first use.

    Folder: ``$PYOCR_HOME`` or ``~/.cache/pyocr``.  Offline? copy the two ``.rten`` files there by hand."""
    d = Path(os.environ.get("PYOCR_HOME") or Path.home() / ".cache" / "pyocr")
    d.mkdir(parents=True, exist_ok=True)
    for n, h in M.items():
        f = d / n
        if f.exists() and sha(f) == h:
            continue
        errors = []
        for u in (U, F):
            t = d / (n + ".part")
            try:
                _fetch(u + n, t)
                if sha(t) != h:
                    raise ValueError("checksum mismatch")
                t.replace(f)
                break
            except Exception as e:
                errors.append(f"{u}: {e}")
            finally:
                t.unlink(missing_ok=True)
        else:
            raise OSError(f"could not download {n}:\n  " + "\n  ".join(errors) + f"\nPlace the file in {d} manually to use pyocr offline.")
    return [str(d / n) for n in M]


# ---------------------------------------------------------------- layout models (optional)
# Preference order for ``layout="auto"``.  Put the file in the model folder (see paths()) or give a path.
# To enable automatic download, upload the file somewhere (e.g. a GitHub release) and add its URL to "urls"
# (or set PYOCR_LAYOUT_URL); the SHA-256 is always verified.
LAYOUT = {
    "doclaynet": {"file": "yolov8n-doclaynet.rten", "sha256": "915df94f276cd76fd8dd1ca1e0d00e0dd79b34100b7001f232539f08b23a3499", "urls": []},
    "publaynet": {"file": "layout_publaynet.rten", "sha256": "440f0dc4e15157760e63bead324a289855183f025829f07293c1ce1c3848ab65", "urls": []},
    "cdla": {"file": "layout_cdla.rten", "sha256": "961fdfa50fd0685451c73e639725a89a5e1069671aecd2a904ca6feffaf74fe8", "urls": []},
}


def home():
    d = Path(os.environ.get("PYOCR_HOME") or Path.home() / ".cache" / "pyocr")
    d.mkdir(parents=True, exist_ok=True)
    return d


def layout_path(spec="auto"):
    """Resolve the layout model.  ``None``/``False`` -> None (rule-based layout only);
    ``"auto"``/``True`` -> best available model in the model folder, or None;
    ``"doclaynet" | "publaynet" | "cdla"`` or a path -> that model (error if it is missing)."""
    if spec is None or spec is False:
        return None
    d = home()
    if spec is True or spec == "auto":
        env = os.environ.get("PYOCR_LAYOUT")
        if env and Path(env).is_file():
            return str(env)
        for name in LAYOUT:
            p = _get_layout(name, d, must=False)
            if p:
                return p
        return None
    if spec in LAYOUT:
        return _get_layout(spec, d, must=True)
    if Path(os.fspath(spec)).is_file():
        return str(spec)
    raise FileNotFoundError(f"layout model not found: {spec!r} (known names: {', '.join(LAYOUT)})")


def _get_layout(name, d, must):
    info = LAYOUT[name]
    f = d / info["file"]
    if f.exists():
        return str(f)
    urls = list(info["urls"]) + ([os.environ["PYOCR_LAYOUT_URL"]] if os.environ.get("PYOCR_LAYOUT_URL") and name == "doclaynet" else [])
    errors = []
    for u in urls:
        t = d / (info["file"] + ".part")
        try:
            _fetch(u, t)
            if sha(t) != info["sha256"]:
                raise ValueError("checksum mismatch")
            t.replace(f)
            return str(f)
        except Exception as e:
            errors.append(f"{u}: {e}")
        finally:
            t.unlink(missing_ok=True)
    if must:
        raise FileNotFoundError(f"layout model {info['file']} not found in {d}" + (("\n  " + "\n  ".join(errors)) if errors else " (copy it there, or pass layout='/path/to/model.rten')"))
    return None


# ---------------------------------------------------------------- Arabic-script recogniser (Arabic, Urdu, Sindhi, Persian)
REC_FILE = "arabic_rec_v5.rten"
REC_SHA256 = "b396dd9a9f8ac8b6c1ec3492d37e7cf73ba608de41690a6e28dc6498b28b1026"  # the fine-tuned model shipped with this release (see scripts/finetune)


def rec_path(spec=None):
    """The Arabic-script recognition model (PP-OCRv5 Arabic mobile, converted to .rten, ~8 MB).

    Looked up in: ``spec`` (a path), ``$PYOCR_REC``, then the model folder.  Rebuild it from the public ONNX with
    ``scripts/convert_arabic_model.py`` if you do not have the file."""
    if spec and Path(os.fspath(spec)).is_file():
        return str(spec)
    env = os.environ.get("PYOCR_REC")
    if env and Path(env).is_file():
        return env
    f = home() / REC_FILE
    if f.exists():
        return str(f)
    raise FileNotFoundError(
        f"Arabic-script model {REC_FILE} not found in {home()}.\n"
        "  Copy it there, or pass OCR(lang='ar', rec_model='/path/arabic_rec_v5.rten'),\n"
        "  or build it: python scripts/convert_arabic_model.py   (downloads the public ONNX and converts it)"
    )
