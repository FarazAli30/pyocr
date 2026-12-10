import sys, pickle, torch, numpy as np, importlib.util
sys.path.insert(0, "/home/claude/ft")
def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
bidi = load_mod("bidi", "/home/claude/pyocr/python/pyocr/bidi.py")
from ft_common import *
torch.set_num_threads(1)
D = [l.rstrip("\n") for l in open("/home/claude/pyocr/python/pyocr/data/arabic_dict.txt", encoding="utf-8")]; CHARS = ["<blank>"] + D + [" "]
NORM = {"ar": {}, "ur": {"ك": "ک", "ي": "ی", "ى": "ی", "ه": "ہ"}, "sd": {"ك": "ڪ"}}
def lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
def read(model, img, lang):
    x = torch.from_numpy(img).float()[None, None].repeat(1, 3, 1, 1); x = (x / 255 - 0.5) / 0.5
    with torch.no_grad(): out = model(x)[0]
    prev, ids = 0, []
    for i in out.argmax(-1).tolist():
        if i != 0 and i != prev: ids.append(i)
        prev = i
    vis = "".join(CHARS[i] for i in ids); t = bidi.visual_to_logical(vis)
    return "".join(NORM[lang].get(c, c) for c in t)
def build(tail_path=None):
    m = load_model()
    if tail_path: make_tail(m).load_state_dict(torch.load(tail_path))
    return m
if __name__ == "__main__":
    tail_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ft_best_tail.pt"
    rows = pickle.load(open("/tmp/ft_test.pkl", "rb")); base = build(); tuned = build(tail_path)
    agg = {}
    for r in rows:
        t = r["truth"].replace(" ", ""); k1 = (r["lang"], "seen fonts" if r["seen"] else "HELD-OUT fonts"); 
        for name, m in (("base", base), ("tuned", tuned)):
            h = read(m, r["img"], r["lang"]).replace(" ", ""); e = lev(h, t)
            for k in (k1, (r["lang"], r["font"])): a = agg.setdefault(k + (name,), [0, 0]); a[0] += e; a[1] += len(t)
    print(f"{'':10s} {'':16s} {'base CER':>9s} {'tuned CER':>10s}")
    for lang in ("ar", "ur", "sd"):
        for grp in ("seen fonts", "HELD-OUT fonts"):
            b, t = agg.get((lang, grp, "base")), agg.get((lang, grp, "tuned"))
            if b: print(f"{lang:10s} {grp:16s} {b[0]/b[1]:9.3f} {t[0]/t[1]:10.3f}")
    print("\nper font:")
    for lang in ("ar", "ur", "sd"):
        for f in ("naskh", "sans", "amiri", "lateef", "dejavu", "mirza", "nastaliq"):
            b, t = agg.get((lang, f, "base")), agg.get((lang, f, "tuned"))
            if b: print(f"  {lang} {f:9s} base {b[0]/b[1]:.3f}  tuned {t[0]/t[1]:.3f}")
