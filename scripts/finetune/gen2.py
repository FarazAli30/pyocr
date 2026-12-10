"""Corrected + Latin-aware training data: a line is only rendered in fonts that contain every one of its characters."""
import random, sys, pickle, numpy as np, glob
from fontTools.ttLib import TTFont
sys.path.insert(0, "/home/claude/ft")
import gen, texts
from gen import render, labels, to_visual, SD, SD_EXTRA, UR, UR_EXTRA, AR, word, number, F
ALL_FONTS = [F+n for n in ("NotoNaskhArabic-Regular.ttf","NotoNaskhArabic-Bold.ttf","NotoSansArabic-Regular.ttf","Amiri-Regular.ttf","Lateef-Regular.ttf","ScheherazadeNew-Regular.ttf",
             "Harmattan-Regular.ttf","NotoKufiArabic[wght].ttf","Cairo[slnt,wght].ttf","Tajawal-Regular.ttf","Almarai-Regular.ttf","Vazirmatn[wght].ttf","NotoNaskhArabic[wght].ttf")]
COV = {f: set(TTFont(f, fontNumber=0).getBestCmap()) for f in ALL_FONTS}
WORDS = ("file user admin password email server update data report invoice order total price version download Windows Linux Android iPhone Python Excel Word Google Microsoft Office "
         "Facebook WhatsApp Zoom Chrome Wi-Fi PDF USB PC TV GPS SMS OK Pro Max Plus Mobile Online Store Market Bank Card Visa Cash Net Web App System Admin Manager Team Project").split()
def latin_token():
    r = random.random(); y = random.randint(2015, 2030); n = random.randint(1, 9999)
    if r < .30: return random.choice(WORDS)
    if r < .42: return f"INV-{y}-{n:04d}"
    if r < .50: return f"ID-{n}" if random.random() < .5 else f"A{random.randint(1,9)}"
    if r < .58: return f"v{random.randint(1,9)}.{random.randint(0,9)}.{random.randint(0,9)}"
    if r < .66: return random.choice(["info","admin","sales","name","user"]) + "@" + random.choice(["example","mail","company"]) + ".com"
    if r < .72: return "www." + random.choice(["example","site","shop","news"]) + random.choice([".com", ".org", ".pk", ".net"])
    if r < .80: return f"{y}/{random.randint(1,12):02d}/{random.randint(1,28):02d}"
    if r < .86: return f"{random.randint(1,12):02d}:{random.randint(0,59):02d}"
    if r < .91: return f"${random.randint(1,9999)}" + random.choice(["", ".50", ".99"])
    if r < .95: return f"{random.randint(1,100)}%"
    return "".join(random.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(random.randint(2, 7)))
def rtl_words(k, style):
    if style == "real": return random.choice(texts.AR_TRAIN + texts.UR_TRAIN + texts.SD_TRAIN).split()
    alpha, extra, p = {"sd": (SD, SD_EXTRA, .75), "ur": (UR, UR_EXTRA, .5), "ar": (AR, None, 0)}[style]
    return [word(alpha, extra, p) for _ in range(k)]
def make_line():
    r = random.random(); style = random.choice(["real", "sd", "sd", "ar", "ur"])
    if r < .25:   # pure Latin / numeric line, left to right
        return " ".join(latin_token() for _ in range(random.randint(1, 4))), "ltr"
    ws = rtl_words(random.randint(2, 5), style)
    if r < .85:   # Arabic-script words with Latin / code tokens in the middle
        for _ in range(random.randint(1, 2)): ws.insert(random.randint(0, len(ws)), latin_token() if random.random() < .8 else number())
    return " ".join(ws), "rtl"
def pick_font(text):
    chars = {c for c in text if c != " "}; fonts = ALL_FONTS[:]; random.shuffle(fonts)
    for f in fonts:
        if all(ord(c) in COV[f] for c in chars): return f
    return None
def make_new(n, seed):
    random.seed(seed); np.random.seed(seed); X, Y, T = [], [], []
    while len(X) < n:
        t, d = make_line(); f = pick_font(t)
        if f is None: continue
        v = to_visual(t) if d == "rtl" else t
        ids = labels(v)
        if ids is None or not (1 <= len(ids) <= 70): continue
        img = render(t, f, random.randint(30, 58), direction=d)
        if img is None or img.shape[1] < 24: continue
        X.append(img); Y.append(ids); T.append(t)
    return X, Y, T
if __name__ == "__main__":
    n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    X, Y, T = make_new(n, seed); pickle.dump((X, Y, T), open(out, "wb")); print(out, len(X), "samples; mean width", np.mean([x.shape[1] for x in X]).round(0)); print(T[:6])
