import io,os,json as J
from pathlib import Path
from dataclasses import asdict
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from ._core import Engine
from .layout import Word,KV,lines,tables,blocks,ents
from .models import paths
def _box(l):return tuple(f(w.box[i] for w in l) for i,f in ((0,min),(1,min),(2,max),(3,max)))
def _tmd(t):
 n=max(map(len,t));r=[x+[""]*(n-len(x)) for x in t];f=lambda x:"|"+"|".join(x)+"|"
 return "\n".join([f(r[0]),f(["---"]*n)]+[f(x) for x in r[1:]])
class Result:
 def __init__(s,ws,im):
  s.words,s.im,L=ws,im,lines(ws);s.size=im.size
  s.lines=[(" ".join(w.text for w in l),_box(l)) for l in L]
  s.text="\n".join(t for t,_ in s.lines)
  s.tables,u=tables(L)
  s.blocks=[" ".join(" ".join(w.text for w in l) for l in b) for b in blocks(L,u)]
  s.kv=dict(m.groups() for t,_ in s.lines if (m:=KV.match(t)))
  s.entities=ents(s.text)
 def to_dict(s):return {"size":s.size,"text":s.text,"blocks":s.blocks,"lines":[{"text":t,"box":b} for t,b in s.lines],"words":[asdict(w) for w in s.words],"tables":s.tables,"key_values":s.kv,"entities":s.entities}
 def json(s,**k):return J.dumps(s.to_dict(),ensure_ascii=False,**k)
 def md(s):return "\n\n".join(s.blocks+[_tmd(t) for t in s.tables])
 def draw(s,p=None):
  im=s.im.copy();d=ImageDraw.Draw(im)
  for w in s.words:d.rectangle(w.box,outline="red",width=2);d.text((w.box[0],max(0,w.box[1]-12)),w.text,fill="blue")
  return im.save(p) if p else im
class OCR:
 def __init__(s):s.e=Engine(*paths())
 def __call__(s,img):
  im=img if isinstance(img,Image.Image) else Image.fromarray(img) if isinstance(img,np.ndarray) else Image.open(io.BytesIO(img) if isinstance(img,bytes) else img)
  im=ImageOps.exif_transpose(im).convert("RGB");w,h=im.size
  return Result([Word(t,tuple(round(v) for v in b)) for l in s.e.run(im.tobytes(),w,h) for t,b in l],im)
_E={"text":"txt","txt":"txt","md":"md","markdown":"md","json":"json"}
_o=None
def run(img,fmt="text",out=None,save=True):
 global _o
 k=_E.get(str(fmt).lower())
 if not k:raise ValueError("fmt: text|md|json")
 _o=_o or OCR();r=_o(img)
 s={"txt":r.text,"md":r.md(),"json":r.json(indent=1)}[k]
 if save and isinstance(img,(str,os.PathLike)):
  p=Path(out) if out else Path(img).with_suffix("."+k)
  if p.is_dir():p=p/(Path(img).stem+"."+k)
  p.write_text(s,encoding="utf-8")
 return s
