"""Languages handled by the Arabic-script recogniser (PP-OCRv5 Arabic mobile, one model for all of them)."""
from __future__ import annotations

from dataclasses import dataclass, field

# The model emits ONE Arabic-script alphabet; letters a language writes differently are mapped here.
# Urdu / Persian never use Arabic kaf, yeh or alef maksura; Sindhi never uses Arabic kaf (it has the swash kaf).
_YEH = {"ي": "ی", "ى": "ی"}
_ASCII_DIGITS = {**{chr(0x0660 + i): str(i) for i in range(10)}, **{chr(0x06F0 + i): str(i) for i in range(10)}}


@dataclass
class Lang:
    code: str
    name: str
    rtl: bool = True
    normalise: dict = field(default_factory=dict)


LANGS = {
    # Arabic never uses the Persian/Urdu/Sindhi look-alikes (keheh, farsi yeh, heh goal, noon ghunna ...)
    "ar": Lang("ar", "Arabic", normalise={"ک": "ك", "ڪ": "ك", "ی": "ي", "ہ": "ه", "ھ": "ه", "ں": "ن"}),
    "ur": Lang("ur", "Urdu", normalise={"ك": "ک", **_YEH, "ه": "ہ"}),
    "sd": Lang("sd", "Sindhi", normalise={"ك": "ڪ"}),
    "fa": Lang("fa", "Persian", normalise={"ك": "ک", **_YEH}),
    "en": Lang("en", "English / Latin", rtl=False),
}
ARABIC_SCRIPT = {"ar", "ur", "sd", "fa"}
ALIASES = {"arabic": "ar", "urdu": "ur", "sindhi": "sd", "persian": "fa", "farsi": "fa", "english": "en", "latin": "en",
           "ara": "ar", "urd": "ur", "snd": "sd", "fas": "fa", "eng": "en"}


def get(code: str) -> Lang:
    c = ALIASES.get(str(code).lower(), str(code).lower())
    if c not in LANGS:
        raise ValueError(f"unknown language {code!r}; available: {', '.join(LANGS)}")
    return LANGS[c]


def to_ascii_digits(text: str) -> str:
    return "".join(_ASCII_DIGITS.get(c, c) for c in text)
