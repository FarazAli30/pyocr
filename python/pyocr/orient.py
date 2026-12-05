"""Orientation scoring: pick the rotation whose OCR output looks most like real text.

The recognition model has no notion of rotation, so a sideways or upside-down page decodes
to confident-looking garbage.  We therefore try candidate rotations and score the output.
"""
from __future__ import annotations

import re

# Very common function words in the Latin-alphabet languages the model covers.
STOP = set(
    """the and of to in is for on with that this are was be as at by from or an it not have has had you your we our
    their he she they his her but if will can all more one new about which when there been were what who would up out
    so do no other into than then them these some only also its may such over any most after use first two how like
    just see now time each many year years between during under before page total date name no number
    de la el en los las que por con para una del se es y o un su al lo como más pero sus le les des du et est pas
    pour dans qui sur il elle une nous vous ils sont avec der die das und ist nicht ein eine mit den von zu auf für
    dem im auch sich es er sie wir ihr di il per che della sono non con da gli nel alla os um uma do da em para com
    na no mais""".split()
)
_ALPHA = re.compile(r"^[A-Za-z][A-Za-z'’-]*[.,;:!?)\]\"”]*$")
_NUM = re.compile(r"^[($€£¥₹#+-]*\d[\d.,:/%\-)]*[A-Za-z%]{0,3}$")
_VOWEL = re.compile(r"[aeiouyAEIOUY]")
_CONS = re.compile(r"[bcdfghjklmnpqrstvwxzBCDFGHJKLMNPQRSTVWXZ]{6,}")


def _token_ok(t: str) -> bool:
    core = t.strip(".,;:!?()[]\"'”“’")
    if not core:
        return False
    if _NUM.match(t):
        return len(core) >= 2
    if not _ALPHA.match(t):
        return False
    letters = re.sub(r"[^A-Za-z]", "", core)
    if len(letters) >= 25:
        return False
    if len(letters) >= 3 and not _VOWEL.search(letters):
        return False
    if _CONS.search(letters):
        return False
    if len(letters) >= 4:
        v = len(_VOWEL.findall(letters)) / len(letters)
        if v < 0.15 or v > 0.75:
            return False
    # mid-word capitals ("wOrDs") are a classic garbage signature (allow CamelCase and ALL CAPS)
    if re.search(r"[a-z][A-Z]{1}[a-z]", letters) and not re.match(r"^[A-Z][a-z]+[A-Z][a-z]+$", letters):
        return False
    return True


def text_score(tokens: list[str]) -> tuple[float, float]:
    """Return (score, quality): score grows with the amount of plausible text, quality = fraction of plausible tokens."""
    if not tokens:
        return 0.0, 0.0
    good = 0
    score = 0.0
    for t in tokens:
        if _token_ok(t):
            good += 1
            score += min(len(t), 8) ** 0.5 + (2.5 if t.lower().strip(".,;:!?()\"'") in STOP else 0.0)
        elif len(t) >= 3:
            score -= 0.5
    return score, good / len(tokens)
