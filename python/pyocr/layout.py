"""Layout analysis: words -> lines -> tables / paragraphs -> reading order.

Pure Python, no model needed (so it is fast to unit-test).  Coordinates are pixels of the
(already rotated / de-skewed) page image, ``box = (x0, y0, x1, y1)``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from statistics import median

# --------------------------------------------------------------------------- data


@dataclass
class Word:
    text: str
    box: tuple
    line: int = -1  # index of the engine's own text line (before our regrouping)
    ink: float = 0.0  # fraction of dark pixels inside the box (bold text has more)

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
    out = [ws[0].text]
    for a, b in zip(ws, ws[1:]):
        out.append("  " if b.box[0] - a.box[2] > 1.25 * h else " ")
        out.append(b.text)
    return "".join(out)


# --------------------------------------------------------------------------- words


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


def _build_table(run):
    h = median(l.h for l in run)
    bands = _bands([l.words for l in run], max(0.8 * h, 6))
    if len(bands) < 2:
        return None
    rows = []
    for l in run:
        cells = [[] for _ in bands]
        for w in l.words:
            k = min(range(len(bands)), key=lambda i: 0 if bands[i][0] <= w.cx <= bands[i][1] else min(abs(w.cx - bands[i][0]), abs(w.cx - bands[i][1])))
            cells[k].append(w)
        rows.append([" ".join(w.text for w in c) for c in cells])
    cols = len(bands)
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


_NUM_COMMA = re.compile(r"^[^\d]*\d{1,3}(,\d{3})+(\.\d+)?[^\d]*$")
_NUM_DOT3 = re.compile(r"^([^\d]*\d{1,3})\.(\d{3})([^\d]*)$")


def fix_numbers(table):
    """Repair the model's habit of reading the thousands comma as a dot ("$38.500" in a column of "$45,000").

    A cell is only touched when (a) its column otherwise uses comma-thousands, or (b) it is a $ / £ / ¥ / ₹ amount
    (a currency with three decimals is essentially never real).  Euro amounts are left alone: "€1.250" is
    perfectly valid in many locales.
    """
    n = max(len(r) for r in table.rows)
    for c in range(n):
        col = [r[c] for r in table.rows if c < len(r)]
        comma = any(_NUM_COMMA.match(x) for x in col)
        for ri, r in enumerate(table.rows):
            if c >= len(r) or "," in r[c]:
                continue
            m = _NUM_DOT3.match(r[c])
            if m and (comma or re.search(r"[$£¥₹]", m.group(1))):
                fixed = f"{m.group(1)},{m.group(2)}{m.group(3)}"
                table.corrections.append({"row": ri, "col": c, "from": r[c], "to": fixed})
                r[c] = fixed


def find_tables(lines, do_fix_numbers=True):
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
        t = _build_table([lines[i] for i in run])
        if t:
            t.line_ids = set(run)
            if do_fix_numbers:
                fix_numbers(t)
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


def xy_cut(items, H):
    """Reading order: columns left-to-right, blocks top-to-bottom (recursive XY-cut)."""
    if len(items) <= 1:
        return list(items)
    cols = _groups(items, 0, 2.0 * H)
    if len(cols) > 1:
        return [i for g in cols for i in xy_cut(g, H)]
    rows = _groups(items, 1, 0.5 * H)
    for k in range(1, len(rows)):
        bottom = [i for g in rows[k:] for i in g]
        if len(_groups(bottom, 0, 2.0 * H)) > 1:  # a heading above a multi-column body
            top = [i for g in rows[:k] for i in g]
            return xy_cut(top, H) + xy_cut(bottom, H)
    return sorted(items, key=lambda i: (i.box[1], i.box[0]))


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


def _reflow(lines, H, right=None):
    """Join the lines of a paragraph: soft-wrapped lines are merged, real line breaks are kept.

    ``right`` is the right margin of the text column; a line that stops well short of it ended on purpose."""
    right = max([l.box[2] for l in lines] + ([right] if right else []))
    out, cur = [], lines[0].text
    for prev, nxt in zip(lines, lines[1:]):
        full = prev.box[2] >= right - 2.5 * H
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
        if b.kind != "paragraph" or len(b.lines) < 2 or any(is_kv(l.text) for l in b.lines):
            return False
        xs = [l.box[0] for l in b.lines]
        if max(xs) - min(xs) > 0.45 * H:
            return False
        near = [i.box[2] for i in lines if abs(i.box[0] - median(xs)) < 4 * H]
        right = max(near) if near else None
        return right is None or all(l.box[2] - l.box[0] <= 0.8 * (right - median(xs) + 1) for l in b.lines)

    cands = [b for b in blocks if candidate(b)]
    ref = sorted(l.box[0] for b in blocks if b not in cands and b.kind != "table" for l in b.lines)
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


def build_blocks(items, body_h, body_ink=0.0):
    """Ordered items -> headings / paragraphs / lists / tables."""
    blocks, cur, prev = [], None, None
    longs = [(i.box[0], i.box[2]) for i in items if i.kind == "line" and len(i.words) >= 5]

    def margin(x0, H):
        r = [b for a, b in longs if abs(a - x0) < 4 * H]
        return max(r) if r else None

    def new(kind="paragraph"):
        nonlocal cur
        cur = Block(kind)
        blocks.append(cur)

    for it in items:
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
            indent = it.box[0] - cur.lines[0].box[0]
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
            b.text = "\n".join(_reflow(b.lines, max(l.h for l in b.lines), margin(b.lines[0].box[0], b.lines[0].h)))
        out.append(b)

    out = _infer_bullets(out, items)

    # merge consecutive list items into one list; demote "maybe" bullets that stand alone
    merged = []
    for b in out:
        if b.kind == "list":
            mk0 = list_marker(b.lines[0].text)
            kind = mk0[0] if mk0 else "bullet"
            if merged and merged[-1].kind == "list" and merged[-1].ordered == (kind == "ordered"):
                merged[-1].lines += b.lines
                merged[-1].items += b.items
                merged[-1].box = union([merged[-1].box, b.box])
                merged[-1].text += "\n" + b.text
                continue
        merged.append(b)
    final = []
    for b in merged:
        if b.kind == "list" and len(b.lines) < 2 and all((list_marker(l.text) or ("",))[0] == "maybe" for l in b.lines):
            b.kind = "paragraph"
            b.items = []
            b.text = "\n".join(_reflow(b.lines, max(l.h for l in b.lines)))
        final.append(b)
    return final


def analyse(words, do_fix_numbers=True):
    """words -> (blocks in reading order, tables)."""
    if not words:
        return [], []
    lines = group_lines(words)
    body_h = median(w.h for w in words)
    tables = find_tables(lines, do_fix_numbers)
    used = set()
    for t in tables:
        used |= t.line_ids
    items = []
    for i, l in enumerate(lines):
        if i in used:
            continue
        for seg in split_segments(l, 2.0):
            items.append(Item(union(w.box for w in seg), "line", seg, l.h))
    for t in tables:
        items.append(Item(t.box, "table", table=t))
    H = median(l.h for l in lines)
    ordered = xy_cut(items, H)
    body_ink = median(w.ink for w in words)
    return build_blocks(ordered, body_h, body_ink), tables


# --------------------------------------------------------------------------- output helpers

_MD_ESC = re.compile(r"([\\`*\[\]<>])")


def md_escape(s, table=False, lead=True):
    s = _MD_ESC.sub(r"\\\1", s)
    s = re.sub(r"(?<!\w)_|_(?!\w)", r"\_", s)
    if table:
        s = s.replace("|", "\\|")
    return re.sub(r"^(\s*)([#>+\-]|\d+[.)])(\s|$)", r"\1\\\2\3", s) if lead else s


def table_md(rows):
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    f = lambda r: "| " + " | ".join(md_escape(c, True) for c in r) + " |"
    return "\n".join([f(rows[0]), "| " + " | ".join(["---"] * n) + " |"] + [f(r) for r in rows[1:]])


def blocks_md(blocks):
    parts = []
    for b in blocks:
        if b.kind == "heading":
            parts.append("#" * b.level + " " + md_escape(b.text, lead=False))
        elif b.kind == "table":
            parts.append(table_md(b.table.rows))
        elif b.kind == "list":
            parts.append("\n".join((f"{i}. " if b.ordered else "- ") + md_escape(t, lead=False) for i, t in enumerate(b.items, 1)))
        else:
            parts.append("  \n".join(md_escape(t) for t in b.text.split("\n")))
    return "\n\n".join(parts)


def blocks_text(blocks):
    parts = []
    for b in blocks:
        if b.kind == "list":
            parts.append("\n".join((f"{i}. " if b.ordered else "- ") + t for i, t in enumerate(b.items, 1)))
        elif b.kind in ("paragraph",):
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
