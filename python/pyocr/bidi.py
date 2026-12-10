"""Minimal bidirectional-text helpers for OCR output (no dependencies).

The recogniser returns characters in *visual* order (left to right as they appear on the page).  For right-to-left
scripts that is the reverse of the reading order, with numbers and Latin words still reading left to right.
This implements the part of UAX #9 that matters for OCR lines: reverse, then restore left-to-right runs.
"""
from __future__ import annotations

import unicodedata

_RTL_RANGES = ((0x0590, 0x08FF), (0xFB1D, 0xFDFF), (0xFE70, 0xFEFF))
NUM_SEP = set(".,:/-%+")


def is_rtl_char(c: str) -> bool:
    o = ord(c)
    return any(a <= o <= b for a, b in _RTL_RANGES) and unicodedata.category(c) not in ("Nd", "Mn", "Sk", "Sm", "Po", "Pd", "Pe", "Ps", "Cf")


def is_number(c: str) -> bool:
    return c.isdigit()  # ASCII, Arabic-Indic and Persian digits: all display left to right inside RTL text


def is_ltr(c: str) -> bool:
    """Strongly left-to-right characters, plus numbers (which also keep their internal order)."""
    return is_number(c) or (c.isalpha() and not is_rtl_char(c))


def rtl_letters(text: str) -> int:
    return sum(1 for c in text if is_rtl_char(c))


def ltr_letters(text: str) -> int:
    return sum(1 for c in text if c.isalpha() and not is_rtl_char(c))


def is_rtl_text(text: str) -> bool:
    r = rtl_letters(text)
    return r > 0 and r >= ltr_letters(text)


def _is_neutral(c: str) -> bool:
    return c == " " or unicodedata.category(c)[0] in "PS"


def visual_to_logical(visual: str) -> str:
    """Characters as laid out left-to-right on the page -> logical (reading) order, assuming an RTL base direction.

    The string is reversed, then every run of Latin letters / digits is turned back.  Neutral characters (space, - . , : / @ _ %)
    between two such characters belong to the run (UAX #9 rule N1), so "INV-2024-0042", "1,250.50" and "info@example.com" stay intact."""
    rev = visual[::-1]
    out, i, n = [], 0, len(rev)
    while i < n:
        if is_ltr(rev[i]):
            j = i + 1
            while j < n:
                if is_ltr(rev[j]):
                    j += 1
                    continue
                k = j
                while k < n and _is_neutral(rev[k]) and k - j < 2:  # at most two neutrals in a row
                    k += 1
                if k > j and k < n and is_ltr(rev[k]):
                    j = k
                else:
                    break
            out.append(rev[i:j][::-1])
            i = j
        else:
            out.append(rev[i])
            i += 1
    return "".join(out)


def word_is_ltr(text: str) -> bool:
    """A word made only of Latin letters / digits (no RTL letters)."""
    return rtl_letters(text) == 0 and any(is_ltr(c) for c in text)


def logical_order(words):
    """Words of one visual line (any order) -> reading order for an RTL line.

    Right to left, except runs of consecutive LTR words (numbers, Latin) which keep their left-to-right order."""
    ws = sorted(words, key=lambda w: -w.box[2])  # rightmost first
    out, run = [], []
    for w in ws:
        if word_is_ltr(w.text):
            run.append(w)
        else:
            out.extend(reversed(run))
            run = []
            out.append(w)
    out.extend(reversed(run))
    return out
