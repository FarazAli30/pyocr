import re
from dataclasses import dataclass
from statistics import median
@dataclass
class Word:
 text:str
 box:tuple
KV=re.compile(r"^\s*([^:：\d][^:：]{0,38}?)\s*[:：]\s*(\S.*)$")
E={"email":r"[\w.+-]+@[\w-]+\.[\w.-]+","url":r"https?://\S+|www\.\S+","phone":r"\+?\d[\d\s().-]{7,}\d","date":r"\b\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}\b","amount":r"[$€£₹]\s?\d[\d,]*(?:\.\d+)?"}
def lines(ws):
 L=[]
 for w in sorted(ws,key=lambda w:w.box[1]+w.box[3]):
  c=(w.box[1]+w.box[3])/2
  for l in L:
   if abs(c-l[0])<(w.box[3]-w.box[1])*.5:l[1].append(w);break
  else:L.append([c,[w]])
 return [sorted(l[1],key=lambda w:w.box[0]) for l in L]
def cells(l):
 h=median(w.box[3]-w.box[1] for w in l);c=[[l[0]]]
 for a,b in zip(l,l[1:]):(c.append([b]) if b.box[0]-a.box[2]>h else c[-1].append(b))
 return [" ".join(w.text for w in x) for x in c]
def tables(L):
 T=[];r=[];k=[];u=set()
 for i,l in enumerate(L+[[]]):
  c=cells(l) if l else []
  if len(c)>1:r.append(c);k.append(i)
  else:
   if len(r)>1:T.append(r);u|=set(k)
   r=[];k=[]
 return T,u
def blocks(L,skip=()):
 B=[];p=None
 for i,l in enumerate(L):
  if i in skip:p=None;continue
  y0=min(w.box[1] for w in l);y1=max(w.box[3] for w in l);x0=l[0].box[0];h=y1-y0
  if p and y0-p[0]<h*.8 and abs(x0-p[1])<h*3:B[-1].append(l)
  else:B.append([l])
  p=(y1,x0)
 return B
def ents(t):return {k:v for k,p in E.items() if (v:=re.findall(p,t))}
