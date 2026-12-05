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
