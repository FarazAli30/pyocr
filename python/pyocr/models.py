import hashlib,os,urllib.request
from pathlib import Path
U="https://ocrs-models.s3-accelerate.amazonaws.com/"
F="https://raw.githubusercontent.com/artcraft-android/pdfcraft-android/main/assets/models/"
M={"text-detection.rten":"f15cfb56bd02c4bf478a20343986504a1f01e1665c2b3a0ad66340f054b1b5ca","text-recognition.rten":"e484866d4cce403175bd8d00b128feb08ab42e208de30e42cd9889d8f1735a6e"}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def paths():
 d=Path(os.environ.get("PYOCR_HOME",Path.home()/".cache"/"pyocr"));d.mkdir(parents=True,exist_ok=True)
 for n,h in M.items():
  f=d/n
  if f.exists() and sha(f)==h:continue
  for u in (U,F):
   try:
    t=d/(n+".part");urllib.request.urlretrieve(u+n,t)
    if sha(t)!=h:raise ValueError("sha")
    t.replace(f);break
   except Exception as e:err=e
  else:raise OSError(f"model download failed: {err}")
 return [str(d/n) for n in M]
