import random, io, sys, pickle, numpy as np, glob
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, "/home/claude/pyocr/python")
from pyocr.bidi import visual_to_logical
import texts
F = "/home/claude/ft/fonts/"
TRAIN_FONTS = [F+"NotoNaskhArabic-Regular.ttf", F+"NotoNaskhArabic-Bold.ttf", F+"NotoSansArabic-Regular.ttf", F+"Amiri-Regular.ttf", F+"Lateef-Regular.ttf",
               F+"ScheherazadeNew-Regular.ttf", F+"Harmattan-Regular.ttf", F+"NotoKufiArabic[wght].ttf"]
TEST_FONTS = {"dejavu": F+"DejaVuSans.ttf", "mirza": F+"Mirza-Regular.ttf"}
D = [l.rstrip("\n") for l in open("/home/claude/pyocr/python/pyocr/data/arabic_dict.txt", encoding="utf-8")]
CHARS = ["<blank>"] + D + [" "]; CIDX = {c: i for i, c in enumerate(CHARS)}
AR = "ءآأؤإئابةتثجحخدذرزسشصضطظعغفقلمنهوىي"
SD = "ابٻڀپتٽٿٺثجڄڃچڇحخدڌڏڊڍذرڙزژسشصضطظعغفڦقڪکگڳڱلمنڻںوهھءي۽"
SD_EXTRA = "ٻڀٽٿٺڄڃڇڌڏڊڍڙڦڪڳڱڻ"
UR = "ابپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوہھءیے"
UR_EXTRA = "ٹڈڑںھہےیکگپچژ"
def word(alpha, extra=None, p_extra=0.0):
    n = random.choice([2,3,3,4,4,5,5,6,7]); w = "".join(random.choice(alpha) for _ in range(n))
    if extra and random.random() < p_extra:
        i = random.randrange(n); w = w[:i] + random.choice(extra) + w[i+1:]
    return w
def number():
    n = random.randint(1, 6); s = "".join(random.choice("0123456789") for _ in range(n)); r = random.random()
    if r < .2: s = "".join(chr(0x0660+int(c)) for c in s)
    elif r < .35: s = "".join(chr(0x06F0+int(c)) for c in s)
    return s
def latin(): return "".join(random.choice("abcdefghijklmnopqrstuvwxyzABCDEF0123456789") for _ in range(random.randint(2,6)))
def rand_line(style):
    k = random.choice([1,2,2,3,3,4,5,6]); ws = []
    for _ in range(k):
        r = random.random()
        if r < .12: ws.append(number())
        elif r < .16: ws.append(latin())
        elif style == "sd": ws.append(word(SD, SD_EXTRA, .75))
        elif style == "ur": ws.append(word(UR, UR_EXTRA, .5))
        else: ws.append(word(AR))
    if random.random() < .1: ws[-1] += random.choice(["،", ".", ":", "؟"])
    return " ".join(ws)
def make_text(pool_real):
    r = random.random()
    if r < .22: return random.choice(pool_real["sd"]) if random.random() < .5 else random.choice(pool_real["ar"] + pool_real["ur"])
    style = random.choices(["sd","ar","ur"], [.55,.25,.20])[0]
    return rand_line(style)
def to_visual(t): return visual_to_logical(t)   # involution: logical <-> visual for an RTL base
def render(text, font_path, size, aug=True, direction="rtl"):
    f = ImageFont.truetype(font_path, size)
    w = int(f.getlength(text, direction=direction)) + 2*size
    im = Image.new("L", (w, int(size*2.4)), 255); d = ImageDraw.Draw(im)
    ink = random.randint(0, 80) if aug else 0
    d.text((size, int(size*.5)), text, font=f, fill=ink, direction=direction)
    a = np.asarray(im) < 200; ys, xs = np.where(a)
    if len(xs) == 0: return None
    sh = ys.max() - ys.min() + 1
    pl = random.randint(2, max(3, int(sh*.5))) if aug else int(sh*.25); pr = random.randint(2, max(3, int(sh*.5))) if aug else int(sh*.25)
    py0 = int(sh*random.uniform(.1,.35)) if aug else int(sh*.25); py1 = int(sh*random.uniform(.1,.35)) if aug else int(sh*.25)
    im = im.crop((max(0, xs.min()-pl), max(0, ys.min()-py0), min(w, xs.max()+pr), min(im.height, ys.max()+py1)))
    if aug:
        bg = random.randint(225, 255)
        if bg != 255:
            arr = np.asarray(im).astype(np.float32); arr = arr * (bg/255.0); im = Image.fromarray(arr.astype(np.uint8))
        if random.random() < .3:
            s = random.uniform(.45, .9); im = im.resize((max(8, int(im.width*s)), max(8, int(im.height*s))), Image.BILINEAR)
        if random.random() < .6: im = im.filter(ImageFilter.GaussianBlur(random.uniform(.3, 1.1)))
        if random.random() < .5: im = im.rotate(random.uniform(-1.3, 1.3), expand=True, fillcolor=bg, resample=Image.BICUBIC)
        sx = random.uniform(.88, 1.12); im = im.resize((max(8, int(im.width*sx)), im.height), Image.BICUBIC)
    s = 48.0 / im.height; im = im.resize((max(24, min(380, round(im.width*s))), 48), Image.BICUBIC)
    arr = np.asarray(im).astype(np.float32)
    if aug:
        if random.random() < .6: arr = arr + np.random.normal(0, random.uniform(1, 7), arr.shape)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        if random.random() < .45:
            b = io.BytesIO(); Image.fromarray(arr).save(b, "JPEG", quality=random.randint(35, 92)); b.seek(0); arr = np.asarray(Image.open(b).convert("L"))
    return arr.astype(np.uint8)
def labels(visual): 
    ids = [CIDX.get(c) for c in visual]
    return None if None in ids else ids
def make_train(n, seed):
    random.seed(seed); np.random.seed(seed)
    pool = {"ar": texts.AR_TRAIN, "ur": texts.UR_TRAIN, "sd": texts.SD_TRAIN}; X, Y, T = [], [], []
    while len(X) < n:
        t = make_text(pool); v = to_visual(t); ids = labels(v)
        if ids is None or not (1 <= len(ids) <= 60): continue
        img = render(t, random.choice(TRAIN_FONTS), random.randint(30, 58))
        if img is None or img.shape[1] < 24: continue
        X.append(img); Y.append(ids); T.append(t)
    return X, Y, T
if __name__ == "__main__":
    n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    X, Y, T = make_train(n, seed); pickle.dump((X, Y, T), open(out, "wb")); print(out, len(X), "samples; mean width", np.mean([x.shape[1] for x in X]).round(0))
