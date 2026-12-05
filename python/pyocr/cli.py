import argparse
import sys
from pathlib import Path

from .ocr import FORMATS, OCR, _render, run


def main(argv=None):
    a = argparse.ArgumentParser(prog="pyocr", description="Image OCR with structured output (text, Markdown, CSV tables, JSON).")
    a.add_argument("img", nargs="+", help="image files, folders or glob patterns")
    a.add_argument("-f", "--fmt", default="text", help="text | md | json | csv (comma separated for several)")
    a.add_argument("-o", "--out", help="output folder or file; without it a single image is printed and nothing is written")
    a.add_argument("-d", "--draw", help="save an overlay image with the detected boxes (single image)")
    a.add_argument("--no-rotate", action="store_true", help="do not try to fix 90/180/270 degree rotation")
    a.add_argument("--no-deskew", action="store_true", help="do not straighten tilted pages")
    n = a.parse_args(argv)
    fmts = [f.strip() for f in n.fmt.split(",")]
    for f in fmts:
        if f.lower() not in FORMATS:
            a.error(f"unknown format {f!r}")
    o = OCR(auto_rotate=not n.no_rotate, deskew=not n.no_deskew)
    if n.draw:
        r = o(n.img[0])
        (r.pages[0] if hasattr(r, "pages") else r).draw(n.draw)
    res = run(n.img if len(n.img) > 1 else n.img[0], fmts, n.out, save=bool(n.out) or len(n.img) > 1 or any(c in n.img[0] for c in '*?[') or Path(n.img[0]).is_dir(), ocr=o)
    if n.out or len(n.img) > 1 or isinstance(res, dict) and len(res) > 1 and not isinstance(next(iter(res.values())), dict):
        count = len(res) if isinstance(res, dict) and len(n.img) == 1 and any(c in n.img[0] for c in "*?[") or len(n.img) > 1 else 1
        print(f"done -> {n.out or 'next to the inputs'}", file=sys.stderr)
    else:
        print(res if isinstance(res, str) else "\n\n".join(f"## {k}\n{v}" for k, v in res.items()))


if __name__ == "__main__":
    main()
