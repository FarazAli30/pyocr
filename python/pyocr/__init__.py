import sys, types
from .ocr import OCR, Document, Result, run
from .layout import Word
from .cache import clear as cache_clear, info as cache_info
__version__ = "0.4.0"
__all__ = ["OCR", "Result", "Document", "Word", "run", "cache_clear", "cache_info"]
class _M(types.ModuleType):
    def __call__(s, *a, **k):
        return run(*a, **k)
sys.modules[__name__].__class__ = _M
