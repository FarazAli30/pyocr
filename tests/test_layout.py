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
    t = Table([["Price"], ["$45,000"], ["$38.500"], ["$52,250"]], (0, 0, 1, 1))
    fix_numbers(t)
    assert t.rows[2][0] == "$38,500" and t.corrections
    sci = Table([["B (ppm)"], ["1.905"], ["1.905"], ["3,809"], ["0.762"]], (0, 0, 1, 1))  # real 3-decimal measurements
    fix_numbers(sci)
    assert [r[0] for r in sci.rows] == ["B (ppm)", "1.905", "1.905", "3,809", "0.762"] and not sci.corrections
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


# ---------------------------------------------------------------- layout-model routing (no model needed: fake regions)
from pyocr.layout import blocks_md, blocks_text
from pyocr.layout_model import Region


def L(t, x, y, h=20, ch=11):
    """one text line as words, `ch` px per character"""
    out, cx = [], x
    for p in t.split():
        out.append(Word(p, (cx, y, cx + ch * len(p), y + h))); cx += ch * len(p) + 8
    return out


def R(role, x0, y0, x1, y1):
    return Region(role, role, 0.9, (x0, y0, x1, y1))


def test_regions_route_each_class():
    words = (L("324", 40, 10) + L("Big Title", 40, 80, 40, 20) + L("Plain body text that wraps across", 40, 160) + L("two lines of a paragraph.", 40, 190)
             + L("first item", 60, 260) + L("Copyright footer", 40, 900))
    regions = [R("page_header", 30, 5, 120, 35), R("title", 30, 70, 400, 130), R("text", 30, 150, 385, 215), R("list_item", 50, 250, 300, 285), R("page_footer", 30, 890, 400, 925)]
    blocks, _ = analyse(words)
    blocks, _ = analyse(words, regions=regions)
    md = blocks_md(blocks)
    assert md.splitlines()[0] == "<!-- page-header: 324 -->"          # furniture does not enter the reading flow
    assert "# Big Title" in md
    assert "Plain body text that wraps across two lines of a paragraph." in md   # soft wrap re-joined
    assert "- first item" in md
    assert md.rstrip().endswith("<!-- page-footer: Copyright footer -->")
    assert "324" not in blocks_text(blocks) and "Copyright" not in blocks_text(blocks)   # not in plain text by default
    assert "324" in blocks_text(blocks, furniture="keep")
    assert "324" not in blocks_md(blocks, furniture="strip") and "page-header" not in blocks_md(blocks, furniture="strip")


def test_box_that_clips_a_word_does_not_tear_the_line():
    words = L("Contact: team@example.com Phone: 555", 40, 100)
    region = R("text", 130, 90, 600, 130)        # starts after "Contact:" (like the real model did)
    blocks, _ = analyse(words, regions=[region])
    assert blocks_text(blocks) == "Contact: team@example.com Phone: 555"


def test_table_region_gets_its_own_columns_and_peels_the_caption():
    words = (L("Table 2. Measured parameters used to calculate the gain factor", 40, 100)  # spans every column
             + L("Name", 40, 160) + L("Qty", 400, 160) + L("Price", 700, 160)
             + L("Pen", 40, 210) + L("10", 400, 210)
             + L("Bag", 40, 260) + L("$4", 700, 260))
    regions = [R("table", 30, 90, 800, 290)]
    blocks, tables = analyse(words, regions=regions)
    assert [t.rows for t in tables] == [[["Name", "Qty", "Price"], ["Pen", "10", ""], ["Bag", "", "$4"]]]
    md = blocks_md(blocks)
    assert md.index("*Table 2.") < md.index("| Name")                     # caption (italic) first, then the table


def test_prose_next_to_a_table_never_merges_into_its_columns():
    words = (L("Alpha", 40, 100) + L("Beta", 400, 100) + L("Gamma", 40, 150) + L("Delta", 400, 150)
             + L("A paragraph of prose lives right below the table here", 40, 260))
    regions = [R("table", 30, 90, 700, 180), R("text", 30, 250, 700, 285)]
    blocks, tables = analyse(words, regions=regions)
    assert len(tables) == 1 and blocks[-1].kind == "paragraph" and "prose" in blocks[-1].text
    assert all("prose" not in c for r in tables[0].rows for c in r)


def test_uncovered_lines_still_fall_back_to_heuristics():
    words = L("Covered paragraph text here", 40, 100) + L("Orphan line the model missed", 40, 400)
    blocks, _ = analyse(words, regions=[R("text", 30, 90, 600, 130)])
    assert "Orphan line the model missed" in blocks_text(blocks)


def test_short_lines_in_a_text_box_are_not_merged_when_column_is_wider():
    words = (L("A long first paragraph that reaches almost to the right edge of the column ok", 40, 100)
             + L("Expand the warehouse", 80, 300) + L("Hire two managers", 80, 330))
    regions = [R("text", 30, 90, 900, 125), R("text", 70, 290, 300, 355)]
    md = blocks_md(analyse(words, regions=regions)[0])
    assert "Expand the warehouse  \nHire two managers" in md
