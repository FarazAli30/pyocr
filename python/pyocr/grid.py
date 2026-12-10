"""Ruled-table detection from pixels: find the horizontal / vertical lines of a grid (Excel, web tables, bordered tables).

Whitespace-based column guessing breaks when cells are left- vs right-aligned or the gaps are narrow; the grid lines
tell us the cells exactly.  Works on light, thin lines (Excel's grey gridlines are only ~15 % darker than the page).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class Grid:
    xs: list  # x of the vertical lines, left to right
    ys: list  # y of the horizontal lines, top to bottom

    @property
    def box(self):
        return (self.xs[0], self.ys[0], self.xs[-1], self.ys[-1])


def _runs(row: np.ndarray, min_len: int, max_gap: int = 3):
    idx = np.flatnonzero(row)
    if idx.size < min_len:
        return []
    br = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = idx[np.r_[0, br + 1]]
    ends = idx[np.r_[br, idx.size - 1]]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s + 1 >= min_len]


def _merge_collinear(lines, tol=2.0, max_gap=20):
    """A gridline interrupted by JPEG noise or overlapping text shows up as several fragments at the same position."""
    out = []
    for c, a, b in sorted(lines):
        for m in out:
            if abs(m[0] - c) <= tol and a - m[2] <= max_gap and b >= m[1] - max_gap:
                m[1], m[2] = min(m[1], a), max(m[2], b)
                break
        else:
            out.append([c, a, b])
    return [tuple(m) for m in out]


def find_grids(im: Image.Image, min_rows: int = 3, min_cols: int = 2):
    """Detect ruled grids.  Returns a list of :class:`Grid` (empty for photos / pages without ruling)."""
    g = np.asarray(im.convert("L"), dtype=np.int16)
    H, W = g.shape
    if H < 40 or W < 80:
        return []
    hist = np.bincount(g.ravel().astype(np.uint8), minlength=256)
    bg = int(hist.argmax())
    if hist[max(0, bg - 6): bg + 7].sum() < 0.25 * g.size:  # no large uniform background -> a photo, skip
        return []
    delta = 9
    d = 3

    def ridges(a, axis):
        """True where a pixel is a thin dark line along `axis`: darker than the pixels d px away on BOTH sides.
        Filled bands / toolbar edges are step edges (only one side differs), so they do not qualify."""
        out = np.zeros(a.shape, dtype=bool)
        if axis == 0:
            out[d:-d] = (a[d:-d] < a[:-2 * d] - delta) & (a[d:-d] < a[2 * d:] - delta)
        else:
            out[:, d:-d] = (a[:, d:-d] < a[:, :-2 * d] - delta) & (a[:, d:-d] < a[:, 2 * d:] - delta)
        return out

    mask_h = ridges(g, 0)
    mask_v = ridges(g, 1)

    def collect(m, min_len):
        """all thin lines along rows of m"""
        out, cur = [], []
        for y in range(m.shape[0]):
            runs = _runs(m[y], min_len)
            nxt = []
            for s, e in runs:
                for c in cur:
                    if min(c["e"], e) - max(c["s"], s) >= 0.7 * min(c["e"] - c["s"], e - s):
                        c["ys"].append(y); c["s"] = min(c["s"], s); c["e"] = max(c["e"], e); nxt.append(c); cur.remove(c)
                        break
                else:
                    nxt.append({"ys": [y], "s": s, "e": e})
            out += [c for c in cur if True]  # lines not continued on this scan line are finished
            cur = nxt
        out += cur
        # keep thin lines only (thick = filled band / toolbar), return (centre, start, end)
        return [((c["ys"][0] + c["ys"][-1]) / 2, c["s"], c["e"]) for c in out if len(c["ys"]) <= 4 and c["ys"][-1] - c["ys"][0] <= 3]

    hl = collect(mask_h, max(60, int(0.12 * W)))
    vl = collect(mask_v.T, max(30, int(0.06 * H)))
    hl, vl = _merge_collinear(hl, 2.0, 30), _merge_collinear(vl, 2.0, 15)
    if len(hl) < min_rows or len(vl) < min_cols + 1:
        return []

    # group horizontal lines that span the same x range
    hl.sort()
    groups = []
    for y, s, e in hl:
        for gp in groups:
            gs, ge = np.median([l[1] for l in gp]), np.median([l[2] for l in gp])
            if min(ge, e) - max(gs, s) >= 0.8 * min(ge - gs, e - s):
                gp.append((y, s, e)); break
        else:
            groups.append([(y, s, e)])
    grids = []
    for gp in groups:
        if len(gp) < min_rows:
            continue
        x0, x1 = float(np.median([l[1] for l in gp])), float(np.median([l[2] for l in gp]))
        gy0, gy1 = min(l[0] for l in gp), max(l[0] for l in gp)
        # the grid's vertical lines are the LONG ones inside this width; short separators (toolbar icons...) are dropped
        cand = [v for v in vl if x0 - 4 <= v[0] <= x1 + 4 and min(v[2], gy1) - max(v[1], gy0) > 0]
        if not cand:
            continue
        longest = max(v[2] - v[1] for v in cand)
        vsel = sorted((v for v in cand if v[2] - v[1] >= 0.6 * longest), key=lambda v: v[0])
        xs = []
        for v in vsel:
            if not xs or v[0] - xs[-1] > 4:
                xs.append(v[0])
        if len(xs) < min_cols + 1:
            continue
        vs, ve = float(np.median([v[1] for v in vsel])), float(np.median([v[2] for v in vsel]))
        ys = []
        for y in sorted(l[0] for l in gp if vs - 4 <= l[0] <= ve + 4):  # only rows the vertical lines actually cross
            if not ys or y - ys[-1] > 4:
                ys.append(y)
        if len(ys) >= min_rows:
            grids.append(Grid([float(x) for x in xs], [float(y) for y in ys]))
    return grids
