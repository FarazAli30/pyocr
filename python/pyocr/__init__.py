import sys, types
from .ocr import OCR, Document, Result, run
from .layout import Word
__version__ = "0.2.0"
__all__ = ["OCR", "Result", "Document", "Word", "run"]
class _M(types.ModuleType):
    def __call__(s, *a, **k):
        return run(*a, **k)
sys.modules[__name__].__class__ = _M
