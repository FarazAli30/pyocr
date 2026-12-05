"""Layout engine tests: pure Python, no model files needed."""
from pyocr.layout import (Word, analyse, blocks_md, estimate_skew, find_tables, fix_numbers, group_lines, split_word, table_md, md_escape, Table)


def W(t, x, y, w=50, h=20, line=-1):
    return Word(t, (x, y, x + w, y + h), line)


def test_lines_survive_mixed_heights():
    # a tall word and a tiny one on the same baseline must stay on one line (old code split them)
    ws = [W("Big", 0, 0, 60, 40), W("a", 80, 14, 12, 12), W("b", 0, 100)]
    assert [len(l.words) for l in group_lines(ws)] == [2, 1]


def test_table_keeps_empty_cells():
    ws = [W("Item", 0, 0), W("Qty", 300, 0), W("Price", 600, 0),
          W("Pen", 0, 40), W("10", 300, 40),                     # price missing
          W("Bag", 0, 80), W("$4", 600, 80)]                      # qty missing
    t = find_tables(group_lines(ws))[0]
    assert t.rows == [["Item", "Qty", "Price"], ["Pen", "10", ""], ["Bag", "", "$4"]]


def test_two_column_prose_is_not_a_table_and_reads_column_by_column():
    L = ["left column starts here", "and keeps on flowing", "down the first column", "until it finally ends"]
    R = ["right column begins now", "with its own sentences", "that must be read after", "the whole left column"]
    ws = []
    for i, (a, b) in enumerate(zip(L, R)):
        for j, t in enumerate(a.split()):
            ws.append(W(t, 50 + j * 70, i * 40, 60))
        for j, t in enumerate(b.split()):
            ws.append(W(t, 900 + j * 70, i * 40, 60))
    blocks, tables = analyse(ws)
    assert not tables
    text = " ".join(b.text for b in blocks)
    assert text.index("left column starts") < text.index("until it finally") < text.index("right column begins")


def test_word_glued_across_a_gap_is_split():
    chars = [("3", 438, 658), ("$", 658, 678), ("1", 678, 695), ("2", 695, 710)]
    out = split_word("3$12", (438, 200, 710, 225), chars)
    assert [w.text for w in out] == ["3", "$12"]


def test_skew_estimate_sign_and_size():
    # text running down to the right by 5 degrees  -> positive (clockwise) tilt
    import math
    ws = []
    for line in range(3):
        for i in range(6):
            x = i * 100
            ws.append(W(f"w{i}", x, line * 80 + x * math.tan(math.radians(5)), 80, 20, line=line))
    assert abs(estimate_skew(ws) - 5) < 0.3


def test_number_repair_is_conservative():
    t = Table([["Price"], ["$45,000"], ["$38.500"]], (0, 0, 1, 1))
    fix_numbers(t)
    assert t.rows[2][0] == "$38,500" and t.corrections
    eur = Table([["Preis"], ["€1.250"], ["€2.500"]], (0, 0, 1, 1))  # euro formats legitimately use dots
    fix_numbers(eur)
    assert eur.rows[1][0] == "€1.250"


def test_markdown_table_and_escaping():
    assert table_md([["a", "b|c"], ["1", ""]]).splitlines() == ["| a | b\\|c |", "| --- | --- |", "| 1 |  |"]
    assert md_escape("2 * 3 <4> _x_") == "2 \\* 3 \\<4\\> \\_x\\_"


def test_heading_list_and_hard_breaks():
    def line(t, y, h=20, x=50):
        out, cx = [], x
        for p in t.split():
            out.append(W(p, cx, y, 10 * len(p), h)); cx += 10 * len(p) + 8
        return out
    ws = (line("Report Title", 0, 44) + line("Some body text that fills a whole line of the page ok", 90)
          + line("1. first", 140) + line("2. second", 175)
          + line("Name: Ann", 260) + line("City: Oslo", 295))
    md = blocks_md(analyse(ws)[0])
    assert md.startswith("# Report Title")
    assert "1. first\n2. second" in md
    assert "Name: Ann  \nCity: Oslo" in md
