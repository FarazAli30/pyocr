"""Layout analysis: words -> lines -> tables / paragraphs -> reading order.

Pure Python, no model needed (so it is fast to unit-test).  Coordinates are pixels of the
(already rotated / de-skewed) page image, ``box = (x0, y0, x1, y1)``.
"""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import median

from .bidi import is_rtl_text, logical_order, word_is_ltr

# --------------------------------------------------------------------------- data


@dataclass
class Word:
    text: str
    box: tuple
    line: int = -1  # index of the engine's own text line (before our regrouping)
    ink: float = 0.0  # fraction of dark pixels inside the box (bold text has more)
    rtl: bool = False  # recognised by a right-to-left language model: the line's base direction is RTL

    @property
    def h(self):
        return max(1, self.box[3] - self.box[1])

    @property
    def cx(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self):
        return (self.box[1] + self.box[3]) / 2


def union(boxes):
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


class Line:
    """Words that sit on one visual line, sorted left to right."""

    def __init__(self, words):
        self.words = sorted(words, key=lambda w: w.box[0])
        self.box = union(w.box for w in self.words)
        self.h = median(w.h for w in self.words)
        self.cy = sum(w.cy for w in self.words) / len(self.words)

    @property
    def text(self):
        return join_words(self.words, self.h)

    def __repr__(self):
        return f"Line({self.text!r})"


def join_words(ws, h):
    if any(w.rtl for w in ws) or is_rtl_text(" ".join(w.text for w in ws)):  # right-to-left line: reading order, not left-to-right on the page
        ws = logical_order(ws)
        out = [ws[0].text]
        for a, b in zip(ws, ws[1:]):
            out.append("  " if max(a.box[0] - b.box[2], b.box[0] - a.box[2]) > 1.25 * h else " ")
            out.append(b.text)
        return "".join(out)
    out = [ws[0].text]
    for a, b in zip(ws, ws[1:]):
        out.append("  " if b.box[0] - a.box[2] > 1.25 * h else " ")
        out.append(b.text)
    return "".join(out)


# --------------------------------------------------------------------------- words


def page_is_rtl(words):
    """True when most words of the page are right-to-left (Arabic, Urdu, Sindhi, Persian, Hebrew ...)."""
    if words and sum(1 for w in words if w.rtl) >= 0.5 * len(words):
        return True
    r = sum(1 for w in words if is_rtl_text(w.text))
    l = sum(1 for w in words if word_is_ltr(w.text) and any(c.isalpha() for c in w.text))
    return r > 0 and r >= l



def split_word(text, box, chars, line=-1):
    """Split an engine "word" that is really several (e.g. two table cells glued together).

    The engine sometimes drops the space between far-apart cells and returns ``3$12.00``.  The
    start position of every character tells the truth: a huge jump between consecutive chars
    means a gap.  (The *right* edge of the char before a gap is stretched over it, so we only
    trust left edges.)
    """
    box = tuple(int(round(v)) for v in box)
    if len(chars) < 3 or len(chars) != len(text):
        return [Word(text, box, line)]
    lefts = [c[1] for c in chars]
    adv = [b - a for a, b in zip(lefts, lefts[1:])]
    h = max(1, box[3] - box[1])
    typical = median(adv) if len(adv) >= 3 else 0.6 * h
    limit = max(2.5 * typical, 1.0 * h)
    cuts = [i + 1 for i, a in enumerate(adv) if a > limit]
    if not cuts:
        return [Word(text, box, line)]
    out, start = [], 0
    for end in cuts + [len(chars)]:
        part = chars[start:end]
        x0 = int(round(part[0][1]))
        last = part[-1]
        x1 = last[2] if end == len(chars) else last[1] + min(last[2] - last[1], 0.8 * h)
        t = "".join(c[0] for c in part)
        if t.strip():
            out.append(Word(t, (x0, box[1], int(round(max(x1, x0 + 1))), box[3]), line))
        start = end
    return out


# --------------------------------------------------------------------------- skew


def estimate_skew(words):
    """Clockwise tilt of the text in degrees (0 = level), from the baselines of the engine's lines.

    Returns ``None`` when there are too few usable lines (the caller then falls back to the pixel-based estimate)."""
    by = {}
    for w in words:
        by.setdefault(w.line, []).append(w)
    est = []
    for ws in by.values():
        if len(ws) < 3:
            continue
        ws = sorted(ws, key=lambda w: w.cx)
        h = median(w.h for w in ws)
        xs = [w.cx for w in ws]
        span = xs[-1] - xs[0]
        if span < 6 * h:
            continue
        ys = [w.cy for w in ws]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den == 0:
            continue
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
        est.append((math.degrees(math.atan(slope)), span))
    if len(est) < 3:  # too few lines to tell a tilt from noise
        return None
    est.sort()
    half = sum(s for _, s in est) / 2
    acc = 0.0
    for a, s in est:  # weighted median
        acc += s
        if acc >= half:
            return a
    return est[-1][0]


# --------------------------------------------------------------------------- lines


def group_lines(words):
    """Group words into visual lines (robust to words of different heights)."""
    ws = sorted(words, key=lambda w: w.cy)
    groups = []  # each: [cy_sum, count, h_median_hint, words]
    for w in ws:
        best, bd = None, None
        for g in groups[-8:]:
            cy = g[0] / g[1]
            tol = 0.5 * max(w.h, g[2])
            d = abs(w.cy - cy)
            if d <= tol and (bd is None or d < bd):
                best, bd = g, d
        if best is None:
            groups.append([w.cy, 1, w.h, [w]])
        else:
            best[0] += w.cy
            best[1] += 1
            best[2] = max(best[2] * 0.7 + w.h * 0.3, 1)
            best[3].append(w)
    lines = [Line(g[3]) for g in groups]
    lines.sort(key=lambda l: l.cy)
    return lines


def split_segments(line, gap_factor):
    """Split a line into runs of words separated by gaps larger than ``gap_factor * line height``."""
    g = gap_factor * line.h
    segs = [[line.words[0]]]
    for a, b in zip(line.words, line.words[1:]):
        if b.box[0] - a.box[2] > g:
            segs.append([b])
        else:
            segs[-1].append(b)
    return segs


# --------------------------------------------------------------------------- tables


@dataclass
class Table:
    rows: list
    box: tuple
    line_ids: set = field(default_factory=set)
    corrections: list = field(default_factory=list)


KV = re.compile(r"^\s*([^:：\d\s][^:：]{0,38}?)\s*[:：]\s*(\S.*)$")


def is_kv(text):
    m = KV.match(text)
    return bool(m) and len(text) <= 70 and not m.group(2).startswith("//") and re.search(r"[A-Za-z]", m.group(1)) is not None


def _bands(rows_words, gmin):
    iv = sorted((w.box[0], w.box[2]) for r in rows_words for w in r)
    bands = [list(iv[0])]
    for a, b in iv[1:]:
        if a - bands[-1][1] >= gmin:
            bands.append([a, b])
        else:
            bands[-1][1] = max(bands[-1][1], b)
    return bands


def _merge_complementary(bands, run, h):
    """A left-aligned header over right-aligned numbers ("Price" ... "70") makes two bands that are never filled in the
    same row.  Neighbouring bands with that signature are one column."""
    def occ(b):
        return [any(b[0] <= w.cx <= b[1] for w in l.words) for l in run]

    i = 0
    while i < len(bands) - 1:
        a, b = occ(bands[i]), occ(bands[i + 1])
        if any(a) and any(b) and not any(x and y for x, y in zip(a, b)) and bands[i + 1][0] - bands[i][1] <= 4 * h:
            bands[i] = [bands[i][0], bands[i + 1][1]]
            del bands[i + 1]
            i = 0
        else:
            i += 1
    return bands


def _build_table(run, strict=True, rtl=False):
    """Lines -> Table.  ``strict=False`` is used when a layout model already said "this is a table"."""
    h = median(l.h for l in run)
    bands = _bands([l.words for l in run], max(0.8 * h, 6))
    bands = _merge_complementary(bands, run, h)
    if len(bands) < 2:
        return None
    rows = []
    for l in run:
        cells = [[] for _ in bands]
        for w in l.words:
            k = min(range(len(bands)), key=lambda i: 0 if bands[i][0] <= w.cx <= bands[i][1] else min(abs(w.cx - bands[i][0]), abs(w.cx - bands[i][1])))
            cells[k].append(w)
        row = [join_words(c, h) if c else "" for c in cells]
        if rtl:  # right-to-left table: the first column is the rightmost one
            row.reverse()
        rows.append(row)
    cols = len(bands)
    if not strict:  # a wrapped cell continues on the next line: first cell empty and the line sits right under the previous one
        merged = [(rows[0], run[0])]
        for r, l in zip(rows[1:], run[1:]):
            prev_r, prev_l = merged[-1]
            if not r[0] and any(r) and l.box[1] - prev_l.box[3] < 0.35 * h:
                for i, c in enumerate(r):
                    if c:
                        prev_r[i] = (prev_r[i] + " " + c).strip()
                merged[-1] = (prev_r, Line(prev_l.words + l.words))
            else:
                merged.append((r, l))
        rows = [m[0] for m in merged]
        return Table(rows, union(l.box for l in run)) if len(rows) >= 2 and cols >= 2 else None
    filled = sum(1 for r in rows for c in r if c)
    if len(rows) < 2 or filled / (len(rows) * cols) < 0.5:
        return None
    ne = [c for r in rows for c in r if c]
    # two-column *prose* (newspaper style) looks like a table: reject it
    if len(ne) >= 6 and cols <= 3 and len(rows) >= 3 and sum(1 for c in ne if len(c.split()) >= 3) / len(ne) >= 0.85:
        return None
    # rows of "Key: value   Key: value" pairs are form fields, not a table
    if len(ne) >= 4 and sum(1 for c in ne if is_kv(c)) / len(ne) >= 0.6:
        return None
    return Table(rows, union(l.box for l in run))


_NUM_COMMA = re.compile(r"^[^\d]*[1-9]\d{0,2}(,\d{3})+(\.\d+)?[^\d]*$")
_NUM_DOT3 = re.compile(r"^([^\d]*[1-9]\d{0,2})\.(\d{3})([^\d]*)$")  # leading digit 1-9: "0.762" can never be a thousands number


def fix_numbers(table):
    """Repair the model's habit of reading the thousands comma as a dot ("$38.500" in a column of "$45,000").

    Deliberately conservative, because wrongly "fixing" a real 3-decimal measurement (1.905) would corrupt data.
    A cell is only changed when (a) at least as many cells of its column already use comma-thousands as cells that
    look like dot-thousands, or (b) it is a $ / £ / ¥ / ₹ amount (three decimals in a currency are essentially never real).
    Euro amounts are left alone: "€1.250" is perfectly valid in many locales.  Every change is logged in ``corrections``."""
    n = max(len(r) for r in table.rows)
    for c in range(n):
        col = [r[c] for r in table.rows if c < len(r)]
        comma = sum(1 for x in col if _NUM_COMMA.match(x))
        dots = sum(1 for x in col if _NUM_DOT3.match(x) and "," not in x)
        for ri, r in enumerate(table.rows):
            if c >= len(r) or "," in r[c]:
                continue
            m = _NUM_DOT3.match(r[c])
            if m and ((comma >= 1 and comma >= dots) or re.search(r"[$£¥₹]", m.group(1))):
                fixed = f"{m.group(1)},{m.group(2)}{m.group(3)}"
                table.corrections.append({"row": ri, "col": c, "from": r[c], "to": fixed})
                r[c] = fixed



_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8", "Z": "2", "G": "6"})


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _subseq(a, b):
    it = iter(b)
    return all(ch in it for ch in a)


def _log(t, r, c, old, new, kind):
    t.corrections.append({"row": r, "col": c, "from": old, "to": new, "kind": kind})
    t.rows[r][c] = new


def _fix_id_columns(t):
    """IDs like P001 / C004: the recogniser reads the zero as the letter O ("PO04").  If a column is clearly made of
    ``<letters><digits>`` codes, repair cells that only differ by look-alike characters.

    The pattern (prefix, digit count) is the one that explains the MOST cells once look-alikes are translated, so
    "PO01" is not mistaken for a 2-letter prefix when most cells read "P0xx"."""
    for c in range(max(len(r) for r in t.rows)):
        body = [(i, r[c]) for i, r in enumerate(t.rows) if i > 0 and c < len(r) and r[c]]
        if len(body) < 4:
            continue
        cands = {(x[:k].upper(), len(x) - k) for _, x in body for k in (1, 2, 3) if x[:k].isalpha() and len(x) > k}

        def fits(x, P, L):
            return len(x) == len(P) + L and x[: len(P)].upper() == P and x[len(P):].translate(_DIGIT_FIX).isdigit()

        if not cands:
            continue
        scored = [(sum(1 for _, x in body if fits(x, P, L)), -len(P), P, L) for P, L in cands]
        n, _, P, L = max(scored)
        if n < max(3, 0.5 * len(body)):
            continue
        for i, x in body:
            if fits(x, P, L):
                new = P + x[len(P):].translate(_DIGIT_FIX)
                if new != x:
                    _log(t, i, c, x, new, "id")


def _fix_numeric_columns(t):
    """In a column that is clearly numbers, "5O" / "l2" are misread digits."""
    num = re.compile(r"^[\d.,]+$")
    for c in range(max(len(r) for r in t.rows)):
        body = [(i, r[c]) for i, r in enumerate(t.rows) if i > 0 and c < len(r) and r[c]]
        if len(body) < 4 or sum(1 for _, x in body if num.match(x)) < 0.7 * len(body):
            continue
        for i, x in body:
            if not num.match(x):
                new = x.translate(_DIGIT_FIX)
                if num.match(new) and sum(ch.isdigit() for ch in x) >= len(x) / 2:
                    _log(t, i, c, x, new, "digit")


def _fix_categories(t):
    """A column of repeated labels (Category, Size, Gender ...): a rare cell one letter away from another value of the
    column is a misread ("Medim" -> "Medium").  Skipped for columns of mostly unique values (names, free text)."""
    for c in range(max(len(r) for r in t.rows)):
        body = [(i, r[c]) for i, r in enumerate(t.rows) if i > 0 and c < len(r) and r[c]]
        n = len(body)
        if n < 5:
            continue
        cnt = Counter(x for _, x in body)
        if len(cnt) > 0.8 * n:
            continue
        for i, x in body:
            if len(x) < 5 or cnt[x] > 1 or any(ch.isdigit() for ch in x):
                continue
            best = None
            for v, k in cnt.items():
                if v == x or len(v) < 5:
                    continue
                d = _lev(x, v)
                if d <= max(1, len(x) // 6) and (k > cnt[x] or (k == cnt[x] and len(v) > len(x) and _subseq(x, v))):
                    if best is None or (d, -k) < best[0]:
                        best = ((d, -k), v)
            if best:  # counts are updated so a fix can never be undone (or swapped) by a later cell
                _log(t, i, c, x, best[1], "label")
                cnt[x] -= 1
                cnt[best[1]] += 1


def repair_table(t):
    """All value repairs for a table (each change is logged in ``t.corrections``)."""
    fix_numbers(t)
    _fix_id_columns(t)
    _fix_numeric_columns(t)
    _fix_categories(t)


def find_tables(lines, do_fix_numbers=True, rtl=False):
    n = len(lines)
    multi = [len(split_segments(l, 1.25)) >= 2 for l in lines]
    runs, cur = [], []

    def flush():
        nonlocal cur
        if sum(1 for i in cur if multi[i]) >= 2:
            runs.append(cur)
        cur = []

    for i, l in enumerate(lines):
        if cur:
            prev = lines[cur[-1]]
            if l.box[1] - prev.box[3] > 2.5 * max(prev.h, l.h):
                flush()
        if multi[i]:
            cur.append(i)
        elif cur and i + 1 < n and multi[i + 1] and len(l.words) <= 4:
            width = union(lines[j].box for j in cur)
            if (l.box[2] - l.box[0]) < 0.6 * (width[2] - width[0]):
                cur.append(i)  # a short row with a single filled cell, sandwiched between table rows
            else:
                flush()
        else:
            flush()
    flush()
    tables = []
    for run in runs:
        t = _build_table([lines[i] for i in run], rtl=rtl)
        if t:
            t.line_ids = set(run)
            if do_fix_numbers:
                repair_table(t)
            tables.append(t)
    return tables


# --------------------------------------------------------------------------- reading order


@dataclass
class Item:
    box: tuple
    kind: str  # "line" | "table"
    words: list = field(default_factory=list)
    h: float = 0.0
    table: Table = None
    block: object = None  # a ready-made Block (layout regions)

    @property
    def text(self):
        return join_words(self.words, self.h)


def _groups(items, axis, min_gap):
    """Split items into groups separated by empty bands (gap >= min_gap) along ``axis`` (0 = x, 1 = y)."""
    its = sorted(items, key=lambda i: i.box[axis])
    groups, end = [[its[0]]], its[0].box[axis + 2]
    for it in its[1:]:
        if it.box[axis] - end >= min_gap:
            groups.append([it])
        else:
            groups[-1].append(it)
        end = max(end, it.box[axis + 2])
    return groups


def xy_cut(items, H, rtl=False):
    """Reading order: columns left-to-right (right-to-left for RTL pages), blocks top-to-bottom (recursive XY-cut)."""
    if len(items) <= 1:
        return list(items)
    cols = _groups(items, 0, 2.0 * H)
    if len(cols) > 1:
        return [i for g in (cols[::-1] if rtl else cols) for i in xy_cut(g, H, rtl)]
    rows = _groups(items, 1, 0.5 * H)
    for k in range(1, len(rows)):
        bottom = [i for g in rows[k:] for i in g]
        if len(_groups(bottom, 0, 2.0 * H)) > 1:  # a heading above a multi-column body
            top = [i for g in rows[:k] for i in g]
            return xy_cut(top, H, rtl) + xy_cut(bottom, H, rtl)
    return sorted(items, key=lambda i: (i.box[1], -i.box[0] if rtl else i.box[0]))


# --------------------------------------------------------------------------- paragraphs / blocks

BULLET = re.compile(r"^\s*([•·●▪◦■○▫–—‣⁃\-*+])\s*(\S.*)$")
AMBIG_BULLET = re.compile(r"^\s*([oe°¢©»>])\s+(\S.*)$")  # glyphs the model often returns for a bullet
ORDERED = re.compile(r"^\s*(\d{1,3}[.)])\s+(\S.*)$")


def list_marker(text):
    """-> (kind, marker, rest) or None.  kind: 'bullet' | 'ordered' | 'maybe'."""
    m = ORDERED.match(text)
    if m:
        return "ordered", m.group(1), m.group(2)
    m = BULLET.match(text)
    if m and (m.group(1) not in "-*+" or text.lstrip()[1:2] == " "):
        return "bullet", m.group(1), m.group(2)
    m = AMBIG_BULLET.match(text)
    if m:
        return "maybe", m.group(1), m.group(2)
    return None


@dataclass
class Block:
    kind: str  # heading | paragraph | list | table
    lines: list = field(default_factory=list)  # list[Item]
    level: int = 0
    ordered: bool = False
    items: list = field(default_factory=list)  # list items (strings)
    table: Table = None
    box: tuple = None
    text: str = ""  # reflowed text
    fixed: bool = False  # built from a layout region: never re-classified by the heuristics
    role: str = ""  # layout role: caption | footnote | formula | page_header | page_footer | figure ...


def _reflow(lines, H, right=None, rtl=False):
    """Join the lines of a paragraph: soft-wrapped lines are merged, real line breaks are kept.

    ``right`` is the right margin of the text column; a line that stops well short of it ended on purpose."""
    if rtl:  # RTL lines start at the right margin and wrap at the LEFT one
        left = min([l.box[0] for l in lines] + ([right] if right else []))
    else:
        right = max([l.box[2] for l in lines] + ([right] if right else []))
    out, cur = [], lines[0].text
    for prev, nxt in zip(lines, lines[1:]):
        full = prev.box[0] <= left + 2.5 * H if rtl else prev.box[2] >= right - 2.5 * H
        if full and not is_kv(prev.text) and not is_kv(nxt.text):
            if cur.endswith("-") and len(cur) > 1 and cur[-2].isalpha() and nxt.text[:1].islower():
                cur = cur[:-1] + nxt.text  # de-hyphenate "inter-" "national"
            else:
                cur += " " + nxt.text
        else:
            out.append(cur)
            cur = nxt.text
    out.append(cur)
    return out



def _infer_bullets(blocks, items):
    """The recogniser drops bullet glyphs ("•" is not in its alphabet) but the text keeps its indent.

    A run of >= 2 short lines that share one left edge, sitting 0.6-2.2 line-heights to the right of a real column
    margin, is treated as a bullet list.  Margins are measured from the *other* blocks only, so wrapped, full-width or
    margin-aligned text is never touched and lists cannot vouch for each other.
    """
    lines = [i for i in items if i.kind == "line"]
    if len(lines) < 4:
        return blocks
    H = median(i.h for i in lines)

    def candidate(b):
        if b.kind != "paragraph" or b.fixed or len(b.lines) < 2 or any(is_kv(l.text) for l in b.lines):
            return False
        xs = [l.box[0] for l in b.lines]
        if max(xs) - min(xs) > 0.45 * H:
            return False
        near = [i.box[2] for i in lines if abs(i.box[0] - median(xs)) < 4 * H]
        right = max(near) if near else None
        return right is None or all(l.box[2] - l.box[0] <= 0.8 * (right - median(xs) + 1) for l in b.lines)

    cands = [b for b in blocks if candidate(b)]
    ref = sorted(l.box[0] for b in blocks if b not in cands and b.kind not in ("table", "figure", "furniture") for l in b.lines)
    if len(ref) < 2:
        return blocks
    clusters, cur = [], [ref[0]]
    for x in ref[1:]:
        if x - cur[-1] <= 0.5 * H:
            cur.append(x)
        else:
            clusters.append(cur)
            cur = [x]
    clusters.append(cur)
    top = max(len(c) for c in clusters)
    margins = [median(c) for c in clusters if len(c) >= max(2, 0.3 * top)]
    for b in cands:
        x0 = median(l.box[0] for l in b.lines)
        if any(0.6 * H <= x0 - m <= 2.2 * H for m in margins) and not any(abs(x0 - m) <= 0.35 * H for m in margins):
            b.kind, b.ordered = "list", False
            b.items = [l.text for l in b.lines]
            b.text = "\n".join(b.items)
    return blocks


def build_blocks(items, body_h, body_ink=0.0, rtl=False):
    """Ordered items -> headings / paragraphs / lists / tables."""
    blocks, cur, prev = [], None, None
    longs = [(i.box[0], i.box[2]) for i in items if i.kind == "line" and len(i.words) >= 5]

    def margin(x0, H, x1=None):
        if rtl:  # the margin that matters is the left one; lines are aligned on the right edge x1
            r = [a for a, b in longs if abs(b - x1) < 4 * H]
            return min(r) if r else None
        r = [b for a, b in longs if abs(a - x0) < 4 * H]
        return max(r) if r else None

    def new(kind="paragraph"):
        nonlocal cur
        cur = Block(kind)
        blocks.append(cur)

    for it in items:
        if it.kind == "block":
            blocks.append(it.block)
            cur = prev = None
            continue
        if it.kind == "table":
            blocks.append(Block("table", table=it.table, box=it.box))
            cur = prev = None
            continue
        txt = it.text
        mk = list_marker(txt)
        cont = False
        if cur is not None and prev is not None and cur.kind in ("paragraph", "list"):
            ref = max(body_h, min(prev.h, it.h))
            pitch = (it.box[1] + it.box[3]) / 2 - (prev.box[1] + prev.box[3]) / 2
            # descenders make line heights jitter by ~30%; real size changes (headings) are bigger
            same_size = max(prev.h, it.h) / max(1.0, min(prev.h, it.h)) <= 1.6 and (prev.h >= 1.4 * body_h) == (it.h >= 1.4 * body_h)
            indent = (cur.lines[0].box[2] - it.box[2]) if rtl else (it.box[0] - cur.lines[0].box[0])
            cont = 0 < pitch <= 2.2 * ref and same_size and indent <= 1.2 * ref and mk is None
            if cont and is_kv(txt) != is_kv(prev.text) and cur.kind != "list":
                cont = False  # a "Key: value" line never merges with prose
        if not cont:
            new("list" if mk else "paragraph")
        cur.lines.append(it)
        prev = it

    # headings: clearly larger type, or a short bold line
    out = []
    for b in blocks:
        if b.fixed:
            out.append(b)
            continue
        if b.kind == "table":
            b.text = "\n".join("\t".join(r) for r in b.table.rows)
            out.append(b)
            continue
        b.box = union(l.box for l in b.lines)
        hh = median(median(w.h for w in l.words) for l in b.lines)
        txt = " ".join(l.text for l in b.lines)
        ink = median(w.ink for l in b.lines for w in l.words)
        ratio = hh / body_h
        eligible = (b.kind == "paragraph" and len(b.lines) <= 2) or (b.kind == "list" and len(b.lines) == 1)
        short = len(b.lines) == 1 and len(txt.split()) <= 8 and not txt.rstrip().endswith((".", ",", ";")) and not is_kv(txt)
        bold = body_ink > 0 and ink >= 1.3 * body_ink
        big = ratio >= 1.4 and len(txt) <= 140
        if eligible and (big or (short and bold and ratio >= 1.1) or (short and bold and ink >= 1.6 * body_ink)):
            b.kind = "heading"
            b.level = 1 if ratio >= 1.7 else 2 if ratio >= 1.4 else 3
            b.text = txt
            out.append(b)
            continue
        if b.kind == "list":
            b.items = []
            for l in b.lines:
                mk = list_marker(l.text)
                if mk or not b.items:
                    b.items.append(mk[2] if mk else l.text)
                else:  # wrapped continuation of the previous item
                    b.items[-1] += " " + l.text
            b.ordered = list_marker(b.lines[0].text)[0] == "ordered"
            b.text = "\n".join(b.items)
        else:
            b.text = "\n".join(_reflow(b.lines, max(l.h for l in b.lines), margin(b.lines[0].box[0], b.lines[0].h, b.lines[0].box[2]), rtl))
        out.append(b)

    if not rtl:  # bullet glyphs sit on the right in RTL text, so the indent trick does not apply
        out = _infer_bullets(out, items)

    # merge consecutive list items into one list; demote "maybe" bullets that stand alone
    merged = []
    for b in out:
        if b.kind == "list":
            if merged and merged[-1].kind == "list" and merged[-1].ordered == b.ordered:
                merged[-1].lines += b.lines
                merged[-1].items += b.items
                merged[-1].box = union([merged[-1].box, b.box])
                merged[-1].text += "\n" + b.text
                continue
        merged.append(b)
    final = []
    for b in merged:
        if b.kind == "list" and not b.fixed and len(b.lines) < 2 and all((list_marker(l.text) or ("",))[0] == "maybe" for l in b.lines):
            b.kind = "paragraph"
            b.items = []
            b.text = "\n".join(_reflow(b.lines, max(l.h for l in b.lines)))
        final.append(b)
    return final


# --------------------------------------------------------------------------- layout regions


def _inside(box, r):
    """Fraction of ``box`` that lies inside region box ``r``."""
    iw = min(box[2], r[2]) - max(box[0], r[0])
    ih = min(box[3], r[3]) - max(box[1], r[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / max(1, (box[2] - box[0]) * (box[3] - box[1]))


def assign_regions(words, regions):
    """Give every line segment to the layout region that contains most of it (>= 50 %); the rest stays unassigned.

    Done per *segment* (not per word) so a box that clips one word off a line cannot tear the line apart."""
    per = [[] for _ in regions]
    rest = []
    for l in group_lines(words):
        for seg in split_segments(l, 2.0):
            box = union(w.box for w in seg)
            best, key = None, None
            for k, r in enumerate(regions):
                f = _inside(box, r.box)
                if f >= 0.5:
                    kk = (-round(f * 20), (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))  # most contained, then smallest region
                    if key is None or kk < key:
                        best, key = k, kk
            (per[best] if best is not None else rest).extend(seg)
    return per, rest


def _item_lines(words):
    return [Item(l.box, "line", l.words, l.h) for l in group_lines(words)]


def _split_paragraphs(lines, body_h):
    paras, cur = [], [lines[0]]
    for prev, nxt in zip(lines, lines[1:]):
        ref = max(body_h, min(prev.h, nxt.h))
        pitch = (nxt.box[1] + nxt.box[3]) / 2 - (prev.box[1] + prev.box[3]) / 2
        if pitch > 2.2 * ref:
            paras.append(cur)
            cur = []
        cur.append(nxt)
    paras.append(cur)
    return paras


def _join_lines(lines):
    """Soft-wrapped lines of ONE item -> a single string (de-hyphenated)."""
    out = lines[0].text
    for l in lines[1:]:
        out = out[:-1] + l.text if out.endswith("-") and len(out) > 1 and out[-2].isalpha() and l.text[:1].islower() else out + " " + l.text
    return out


def _text_blocks(lines, body_h, role, right=None, rtl=False):
    out = []
    for para in _split_paragraphs(lines, body_h):
        H = max(l.h for l in para)
        out.append(Block("paragraph", lines=para, text="\n".join(_reflow(para, H, right, rtl)), box=union(l.box for l in para), fixed=True, role=role))
    return out


def region_blocks(role, words, region, body_h, fix, right=None, rtl=False):
    """One layout region + the words in it -> ready-made blocks (fixed=True)."""
    if not words:
        return [Block("figure", box=region.box, fixed=True, role="figure")] if role == "figure" else []
    lines = _item_lines(words)
    box = union(l.box for l in lines)
    if role == "figure" and len(words) >= 8 and len(lines) >= 2 and len(words) / len(lines) >= 3:
        role = "text"  # a "figure" full of prose lines is text the detector was unsure about (chart labels are short)
    mk = dict(fixed=True, role=role)
    if role == "figure":
        return [Block("figure", lines=lines, text="\n".join(l.text for l in lines), box=region.box, **mk)]
    if role in ("page_header", "page_footer"):
        return [Block("furniture", lines=lines, text=" ".join(l.text for l in lines), box=box, **mk)]
    if role == "table":
        rows_l = group_lines(words)
        idx = [i for i, l in enumerate(rows_l) if len(split_segments(l, 1.25)) >= 2]
        t = None
        if len(idx) >= 2:
            lo, hi = idx[0], idx[-1]
            t = _build_table(rows_l[lo:hi + 1], strict=False, rtl=rtl)  # columns come from the tabular rows only
        if t:
            if fix:
                repair_table(t)
            # a title / note inside the table box is a caption, not a table row
            conv = lambda ls: [Item(l.box, "line", l.words, l.h) for l in ls]
            before = _text_blocks(conv(rows_l[:lo]), body_h, "caption", None, rtl) if lo else []
            after = _text_blocks(conv(rows_l[hi + 1:]), body_h, "caption", None, rtl) if hi + 1 < len(rows_l) else []
            tb = Block("table", table=t, box=t.box, text="\n".join("\t".join(r) for r in t.rows), **mk)
            return before + [tb] + after
        role = "text"  # not tabular after all: treat as prose
        mk["role"] = "text"
    if role in ("title", "section_header"):
        htxt = " ".join(l.text for l in lines)
        if role == "section_header" and (is_kv(htxt) or len(htxt) > 160):  # a form line / a paragraph, not a heading
            return _text_blocks(lines, body_h, "text", right, rtl)
        ratio = median(w.h for l in lines for w in l.words) / body_h
        level = 1 if role == "title" else (1 if ratio >= 1.7 else 2 if ratio >= 1.3 else 3)
        return [Block("heading", lines=lines, level=level, text=" ".join(l.text for l in lines), box=box, **mk)]
    if role in ("list_item", "list"):
        parts = [lines] if role == "list_item" else [[l] for l in lines]
        if role == "list":  # a whole list in one box: soft-wrapped lines belong to one item
            right = max(l.box[2] for l in lines)
            H = median(l.h for l in lines)
            parts, cur = [], [lines[0]]
            for prev, nxt in zip(lines, lines[1:]):
                if prev.box[2] >= right - 2.5 * H and not list_marker(nxt.text):  # soft-wrapped continuation of the same item
                    cur.append(nxt)
                else:
                    parts.append(cur)
                    cur = [nxt]
            parts.append(cur)
        items, ordered = [], False
        for ls in parts:
            t = _join_lines(ls)
            m = list_marker(t)
            if m and m[0] in ("ordered", "bullet"):
                ordered = ordered or m[0] == "ordered"
                t = m[2]
            items.append(t)
        return [Block("list", lines=lines, items=items, ordered=ordered, text="\n".join(items), box=box, **mk)]
    return _text_blocks(lines, body_h, role, right, rtl)  # text / caption / footnote / formula


def _seq_letters(cells):
    cs = [c for c in cells if c]
    return len(cs) >= 3 and all(re.fullmatch(r"[A-Z]{1,2}", c) for c in cs) and sum(1 for a, b in zip(cs, cs[1:]) if len(a) == len(b) == 1 and ord(b) - ord(a) == 1) >= 0.6 * (len(cs) - 1)


def _seq_numbers(cells):
    cs = [c for c in cells if c]
    if len(cs) < 3 or not all(re.fullmatch(r"\d{1,5}", c) for c in cs):
        return False
    v = [int(c) for c in cs]
    return sum(1 for a, b in zip(v, v[1:]) if b == a + 1) >= 0.6 * (len(v) - 1)


def clean_grid_rows(rows):
    """Drop empty rows / columns and spreadsheet chrome (the ``A B C D`` header row and the ``1 2 3`` index column)."""
    for _ in range(2):
        rows = [r for r in rows if any(r)]
        if not rows:
            return rows
        keep = [c for c in range(len(rows[0])) if any(r[c] for r in rows)]
        rows = [[r[c] for c in keep] for r in rows]
        if rows and _seq_letters(rows[0]):
            rows = rows[1:]
        if rows and len(rows[0]) > 1 and _seq_numbers([r[0] for r in rows]):
            rows = [r[1:] for r in rows]
    return rows


def grid_blocks(words, grids, fix, rtl=False):
    """Ruled tables found from the pixels: every word inside a grid goes to the exact cell its centre lies in.

    Also removes the spreadsheet chrome next to the grid (the ``A B C`` letters above, the ``1 2 3`` numbers to the left)."""
    blocks, rest = [], list(words)
    for gr in grids:
        x0, y0, x1, y1 = gr.box
        pitch = median([b - a for a, b in zip(gr.ys, gr.ys[1:])])
        inside = [w for w in rest if x0 <= w.cx <= x1 and y0 <= w.cy <= y1]
        ids = {id(w) for w in inside}
        cells = [[[] for _ in range(len(gr.xs) - 1)] for _ in range(len(gr.ys) - 1)]
        for w in inside:
            ci = min(max(bisect.bisect_right(gr.xs, w.cx) - 1, 0), len(gr.xs) - 2)
            ri = min(max(bisect.bisect_right(gr.ys, w.cy) - 1, 0), len(gr.ys) - 2)
            cells[ri][ci].append(w)
        rows = [[" ".join(l.text for l in group_lines(c)) if c else "" for c in r] for r in cells]
        if rtl:
            rows = [r[::-1] for r in rows]
        rows = clean_grid_rows(rows)
        # chrome just outside the lattice: column letters above, row numbers to the left
        above = [w for w in rest if id(w) not in ids and x0 <= w.cx <= x1 and y0 - 1.3 * pitch <= w.cy < y0 and re.fullmatch(r"[A-Z]{1,2}", w.text)]
        left = [w for w in rest if id(w) not in ids and y0 <= w.cy <= y1 and x0 - max(60, 2 * (gr.xs[1] - gr.xs[0]) / 3) <= w.cx < x0 and re.fullmatch(r"\d{1,5}", w.text)]
        if len(above) >= 3:
            ids |= {id(w) for w in above}
        if len(left) >= 3:
            ids |= {id(w) for w in left}
        rest = [w for w in rest if id(w) not in ids]
        if len(rows) < 2 or len(rows[0]) < 2:
            rest += inside  # not a real table after cleaning: give the words back
            continue
        t = Table(rows, gr.box)
        if fix:
            repair_table(t)
        blocks.append(Block("table", table=t, box=gr.box, text="\n".join("\t".join(r) for r in t.rows), fixed=True, role="table"))
    return blocks, rest


def analyse(words, do_fix_numbers=True, regions=None, grids=None, size=None):
    """words (+ optional layout regions / pixel grids) -> (blocks in reading order, tables in reading order).

    * grids: ruled tables read from the pixels (exact cells) - they take precedence over everything else;
    * regions: every region becomes a block according to its class (heading / list / table / paragraph / figure / page header...);
    * lines nothing covers are still handled by the rule-based path."""
    if not words:
        return [], []
    body_h = median(w.h for w in words)
    body_ink = median(w.ink for w in words)
    rtl = page_is_rtl(words)
    items, rest = [], words
    screenshot = False
    if grids:
        gblocks, rest = grid_blocks(words, grids, do_fix_numbers, rtl)
        for b in gblocks:
            items.append(Item(b.box, "block", block=b))
        if gblocks and size:
            area = sum((b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) for b in gblocks)
            screenshot = area >= 0.15 * size[0] * size[1]  # a window dominated by a grid: the rest is app chrome, not tables
        if regions:  # a layout "table" box over a grid we already read is redundant
            regions = [r for r in regions if not (r.role == "table" and any(_inside(b.box, r.box) >= 0.3 for b in gblocks))]
    if regions and rest:
        per, rest = assign_regions(rest, regions)
        prose = [g.box for g in regions if g.role in ("text", "list_item", "caption", "footnote")]

        def column_right(box):
            """Right margin of the text column this region sits in (from neighbouring prose regions): a line that stops
            well short of it ended on purpose.  Without it, a tight box around a few short lines would look 'full'."""
            w = box[2] - box[0]
            near = [b for b in prose if min(box[2], b[2]) - max(box[0], b[0]) >= 0.5 * w]
            if rtl:  # RTL lines wrap at the left margin
                return min(b[0] for b in near) if near else None
            return max(b[2] for b in near) if near else None

        for r, ws in zip(regions, per):
            role = "text" if screenshot and r.role == "table" else r.role  # app chrome that looks tabular stays text
            for b in region_blocks(role, ws, r, body_h, do_fix_numbers, column_right(r.box), rtl):
                items.append(Item(b.box, "block", block=b))
    if rest:
        lines = group_lines(rest)
        used = set()
        found = [] if screenshot else find_tables(lines, do_fix_numbers, rtl)
        for t in found:
            used |= t.line_ids
        for i, l in enumerate(lines):
            if i in used:
                continue
            for seg in split_segments(l, 2.0):
                items.append(Item(union(w.box for w in seg), "line", seg, l.h))
        for t in found:
            items.append(Item(t.box, "table", table=t))
    H = median(l.h for l in group_lines(words))
    blocks = build_blocks(xy_cut(items, H, rtl), body_h, body_ink, rtl)
    return blocks, [b.table for b in blocks if b.kind == "table"]


# --------------------------------------------------------------------------- output helpers

_MD_ESC = re.compile(r"([\\`*\[\]<>])")


def md_escape(s, table=False, lead=True):
    s = _MD_ESC.sub(r"\\\1", s)
    s = re.sub(r"(?<!\w)_|_(?!\w)", r"\_", s)
    if table:
        s = s.replace("|", "\\|")
    return re.sub(r"^(\s*)([#>+\-]|\d+[.)])(\s|$)", r"\1\\\2\3", s) if lead else s


def table_md(rows, escape=True):
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    cell = (lambda c: md_escape(c, True, lead=False)) if escape else (lambda c: c.replace("|", "\\|"))  # a pipe would break the table
    f = lambda r: "| " + " | ".join(cell(c) for c in r) + " |"
    return "\n".join([f(rows[0]), "| " + " | ".join(["---"] * n) + " |"] + [f(r) for r in rows[1:]])


def blocks_md(blocks, reflow=True, escape=True, furniture="comment", figures="quote"):
    """Markdown for the blocks.

    reflow=False keeps every line break exactly as printed in ``text`` (no re-joining of wrapped lines);
    escape=False leaves characters like * _ < > untouched.  ``faithful`` output = both off.
    furniture: page headers / footers as an HTML ``comment`` (default), ``strip``ped or ``keep``t as text."""
    esc = (lambda t, **k: md_escape(t, **k)) if escape else (lambda t, **k: t)
    parts = []
    for b in blocks:
        if b.kind == "heading":
            parts.append("#" * b.level + " " + esc(b.text, lead=False))
        elif b.kind == "table":
            parts.append(table_md(b.table.rows, escape))
        elif b.kind == "list":
            parts.append("\n".join((f"{i}. " if b.ordered else "- ") + esc(t, lead=False) for i, t in enumerate(b.items, 1)))
        elif b.kind == "furniture":
            if furniture == "comment":
                parts.append(f"<!-- {b.role.replace('_', '-')}: " + b.text.replace("--", "- -") + " -->")
            elif furniture == "keep":
                parts.append(esc(b.text))
        elif b.kind == "figure":
            parts.append("<!-- figure -->" + ("\n\n" + "\n".join("> " + esc(l.text) for l in b.lines) if b.lines and figures == "quote" else ""))
        else:
            lines = b.text.split("\n") if reflow else [l.text for l in b.lines]
            t = "  \n".join(esc(x) for x in lines)
            if b.role == "caption" and escape and "*" not in t:  # captions in italics (not in faithful mode)
                t = "*" + " ".join(esc(x) for x in b.text.split("\n")) + "*"
            parts.append(t)
    return "\n\n".join(parts)


def blocks_text(blocks, furniture="comment", figures="quote"):
    parts = []
    for b in blocks:
        if b.kind == "list":
            parts.append("\n".join((f"{i}. " if b.ordered else "- ") + t for i, t in enumerate(b.items, 1)))
        elif b.kind == "furniture":
            if furniture == "keep":
                parts.append(b.text)
        elif b.kind == "figure":
            if b.text and figures == "quote":
                parts.append(b.text)
        elif b.kind == "paragraph":
            parts.append("\n".join(l.text for l in b.lines))
        else:
            parts.append(b.text)
    return "\n\n".join(parts)


E = {
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "url": r"https?://[^\s,;)]+|www\.[^\s,;)]+",
    "date": r"\b\d{4}[/.-]\d{1,2}[/.-]\d{1,2}\b|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b",
    "phone": r"(?<![\w/.-])\+?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?![\w/-])",
    "amount": r"[$€£₹¥]\s?\d[\d,]*(?:\.\d+)?",
}


def ents(t):
    out = {}
    dates = re.findall(E["date"], t)
    for k, p in E.items():
        v = re.findall(p, t)
        if k == "phone":
            v = [x for x in v if x not in dates and len(re.sub(r"\D", "", x)) >= 7]
        if v:
            out[k] = list(dict.fromkeys(v))
    return out
