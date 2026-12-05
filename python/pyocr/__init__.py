import sys,types
from .ocr import OCR,Result,run
from .layout import Word
__version__="0.1.0"
class _M(types.ModuleType):
 def __call__(s,*a,**k):return run(*a,**k)
sys.modules[__name__].__class__=_M
