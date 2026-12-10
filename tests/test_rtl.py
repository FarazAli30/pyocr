"""Right-to-left support: bidi conversion and RTL layout (no model files needed)."""
from pyocr.bidi import is_rtl_text, logical_order, visual_to_logical as v2l, word_is_ltr
from pyocr.layout import Word, analyse, blocks_md, blocks_text, group_lines, join_words, page_is_rtl


def test_visual_to_logical_reverses_arabic_and_keeps_numbers_and_latin():
    assert v2l("دنتسملا اذه") == "هذا المستند"                         # pure RTL: reversed
    logical = "رقم INV-2024-0042 هنا"
    visual = "انه INV-2024-0042 مقر"                                  # as laid out on the page
    assert v2l(visual) == logical and v2l(logical) == visual           # an involution
    assert v2l("1,250.50") == "1,250.50" and v2l("info@example.com") == "info@example.com"
    assert v2l("2024 يف مكب") == "بكم في 2024"                          # a number to the left of the Arabic words that follow it


def test_involution_on_mixed_strings():
    for t in ["مرحبا 123 بكم", "تم فتح Excel في 2024", "الهاتف 0501234567 والبريد info@example.com", "سنڌي ٻولي ڏاڍي مٺي آهي"]:
        assert v2l(v2l(t)) == t


def W(t, x0, x1, y0=0, y1=20, rtl=True):
    return Word(t, (x0, y0, x1, y1), rtl=rtl)


def test_line_words_read_right_to_left_but_numbers_and_latin_runs_keep_their_order():
    # logical: "السعر 1,250.50 دولار"  -> on the page, rightmost word first
    ws = [W("دولار", 40, 100), W("1,250.50", 120, 220), W("السعر", 240, 320)]
    assert join_words(ws, 20) == "السعر 1,250.50 دولار"
    # consecutive numbers keep the order in which they are displayed (left to right), after the Arabic word on their right
    assert [w.text for w in logical_order([W("2025", 10, 60), W("2024", 70, 120), W("عام", 140, 200)])] == ["عام", "2025", "2024"]
    assert word_is_ltr("2024") and word_is_ltr("Excel") and not word_is_ltr("عام") and is_rtl_text("مرحبا Excel")


def test_base_direction_comes_from_the_language_not_from_letter_counts():
    # a long email address must not flip a Arabic line to left-to-right
    ws = [W("الهاتف", 600, 680), W("0501234567", 440, 580), W("والبريد", 330, 420), W("info@example.com", 100, 310)]
    assert join_words(ws, 20) == "الهاتف 0501234567 والبريد info@example.com"


def prose_column(words, x_right, y0):
    """3 lines of 5 Arabic words each, right-aligned at x_right (looks like prose, not like a table)"""
    out = []
    for r in range(3):
        for i, t in enumerate(words[r * 5:(r + 1) * 5]):
            out.append(W(t, x_right - (i + 1) * 80, x_right - i * 80 - 10, y0 + r * 40, y0 + r * 40 + 20))
    return out


def test_two_columns_are_read_right_column_first():
    right = prose_column(["أولا", "ثانيا", "ثالثا", "رابعا", "خامسا", "سادسا", "سابعا", "ثامنا", "تاسعا", "عاشرا", "حادي", "ثاني", "ثالث", "رابع", "خامس"], 1400, 0)
    left = prose_column(["بيت", "باب", "بحر", "بنت", "بدر", "تمر", "تين", "توت", "تاج", "ثوب", "جمل", "جبل", "جسر", "جزر", "جلد"], 500, 0)
    blocks, tables = analyse(right + left)
    text = blocks_text(blocks)
    assert page_is_rtl(right + left) and not tables
    assert text.index("أولا") < text.index("خامس") < text.index("بيت")   # the whole right column first, then the left one


def test_rtl_table_first_column_is_the_rightmost():
    rows = [["الاسم", "المدينة", "العمر"], ["أحمد", "القاهرة", "25"], ["ليلى", "بغداد", "28"]]
    ws = []
    for r, row in enumerate(rows):
        for c, t in enumerate(row):                                   # column 0 is placed on the right
            x1 = 900 - c * 300
            ws.append(W(t, x1 - 9 * len(t) - 20, x1 - 20, r * 50, r * 50 + 24))
    _, tables = analyse(ws)
    assert tables and tables[0].rows == rows


def test_rtl_paragraph_wraps_at_the_left_margin():
    words = ["كلمة", "جملة", "نص", "فقرة", "سطر", "حرف", "صفحة", "كتاب"]
    lines = [[W(words[i], 100 + i * 90, 170 + i * 90, y, y + 20) for i in range(8)] for y in (0, 40)]
    lines.append([W(words[i], 730 + i * 90 - 90, 800 + i * 90 - 90, 80, 100) for i in range(2)][::-1][:0] or [W("نهاية", 650, 720, 80, 100), W("الفقرة", 730, 800, 80, 100)])
    ws = [w for l in lines for w in l]
    md = blocks_md(analyse(ws)[0]).splitlines()
    # both full lines AND the short last line are one soft-wrapped paragraph; words come out in reading order (right to left)
    assert len(md) == 1 and md[0].startswith("كتاب") and md[0].endswith("الفقرة نهاية") and md[0].split().count("كلمة") == 2
