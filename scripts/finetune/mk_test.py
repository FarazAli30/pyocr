import sys, pickle, numpy as np
sys.path.insert(0, "/home/claude/ft")
from PIL import Image, ImageDraw, ImageFont
import texts
F = "/home/claude/ft/fonts/"
FONTS = {  # name: (path, seen_in_training)
 "naskh": (F+"NotoNaskhArabic-Regular.ttf", True), "sans": (F+"NotoSansArabic-Regular.ttf", True), "amiri": (F+"Amiri-Regular.ttf", True), "lateef": (F+"Lateef-Regular.ttf", True),
 "dejavu": (F+"DejaVuSans.ttf", False), "mirza": (F+"Mirza-Regular.ttf", False), "nastaliq": ("/home/claude/fonts/NotoNastaliqUrdu-Regular.ttf", False)}
SETS = {"ar": texts.AR_TEST, "ur": texts.UR_TEST, "sd": texts.SD_TEST}
def render(text, font, size):
    f = ImageFont.truetype(font, size); w = int(f.getlength(text, direction="rtl")) + 4*size
    im = Image.new("L", (w, size*3), 255); ImageDraw.Draw(im).text((2*size, size), text, font=f, fill=0, direction="rtl")
    a = np.asarray(im) < 128; ys, xs = np.where(a); p = max(3, size//8)
    im = im.crop((max(0, xs.min()-p), max(0, ys.min()-p), xs.max()+p, ys.max()+p)); s = 48/im.height
    return np.asarray(im.resize((max(16, round(im.width*s)), 48), Image.BICUBIC)).astype(np.uint8)
rows = []
for lang, sents in SETS.items():
    for fname, (path, seen) in FONTS.items():
        if fname == "nastaliq" and lang != "ur": continue
        for size in (36, 52):
            for t in sents:
                try: rows.append({"lang": lang, "font": fname, "seen": seen, "size": size, "truth": t, "img": render(t, path, size)})
                except Exception as e: pass
pickle.dump(rows, open("/tmp/ft_test.pkl", "wb")); print(len(rows), "test lines")
