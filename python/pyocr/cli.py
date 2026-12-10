import argparse
import sys
from pathlib import Path

from .ocr import FORMATS, OCR, _render, run


def main(argv=None):
    a = argparse.ArgumentParser(prog="pyocr", description="Image OCR with structured output (text, Markdown, CSV tables, JSON).")
    a.add_argument("img", nargs="*", help="image files, folders or glob patterns")
    a.add_argument("-f", "--fmt", default="text", help="text | md | json | csv (comma separated for several)")
    a.add_argument("-o", "--out", help="output folder or file; without it a single image is printed and nothing is written")
    a.add_argument("-d", "--draw", help="save an overlay image with the detected boxes (single image)")
    a.add_argument("--faithful", action="store_true", help="Markdown that keeps the exact line breaks and characters of the text output")
    a.add_argument("--no-cache", action="store_true", help="ignore the result cache (default: unchanged images are answered instantly)")
    a.add_argument("--clear-cache", action="store_true", help="delete all cached results and exit")
    a.add_argument("--layout", default="auto", help="layout model: auto (default; used if found), doclaynet, publaynet, cdla, none, or a .rten path")
    a.add_argument("--furniture", default="comment", choices=["comment", "strip", "keep"], help="page headers/footers in Markdown: HTML comment (default), strip, or keep")
    a.add_argument("--figures", default="quote", choices=["quote", "skip"], help="text found inside figures: quote it, or leave only a <!-- figure --> marker")
    a.add_argument("--lang", default="en", help="en (default) | ar | ur | sd | fa  (right-to-left Arabic-script documents)")
    a.add_argument("--digits", default="keep", choices=["keep", "ascii"], help="ascii: convert Arabic-Indic / Persian digits to 0-9")
    a.add_argument("--no-rotate", action="store_true", help="do not try to fix 90/180/270 degree rotation")
    a.add_argument("--no-deskew", action="store_true", help="do not straighten tilted pages")
    n = a.parse_args(argv)
    if n.clear_cache:
        from .cache import clear
        print(f"removed {clear()} cached result(s)", file=sys.stderr)
        return
    if not n.img:
        a.error("give at least one image")
    fmts = [f.strip() for f in n.fmt.split(",")]
    for f in fmts:
        if f.lower() not in FORMATS:
            a.error(f"unknown format {f!r}")
    o = OCR(auto_rotate=not n.no_rotate, deskew=not n.no_deskew, layout=None if n.layout.lower() == "none" else n.layout, furniture=n.furniture, figures=n.figures, lang=n.lang, digits=n.digits)
    if n.draw:
        r = o(n.img[0])
        (r.pages[0] if hasattr(r, "pages") else r).draw(n.draw)
    res = run(n.img if len(n.img) > 1 else n.img[0], fmts, n.out, save=bool(n.out) or len(n.img) > 1 or any(c in n.img[0] for c in '*?[') or Path(n.img[0]).is_dir(), ocr=o, faithful=n.faithful, cache=False if n.no_cache else None)
    if n.out or len(n.img) > 1 or isinstance(res, dict) and len(res) > 1 and not isinstance(next(iter(res.values())), dict):
        count = len(res) if isinstance(res, dict) and len(n.img) == 1 and any(c in n.img[0] for c in "*?[") or len(n.img) > 1 else 1
        print(f"done -> {n.out or 'next to the inputs'}", file=sys.stderr)
    else:
        print(res if isinstance(res, str) else "\n\n".join(f"## {k}\n{v}" for k, v in res.items()))


if __name__ == "__main__":
    main()
