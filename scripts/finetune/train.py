import sys, os, time, pickle, random, math, torch, numpy as np
sys.path.insert(0, "/home/claude/ft")
from ft_common import *
torch.set_num_threads(1); torch.manual_seed(0); random.seed(0)
EPOCHS, BUDGET, LR = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
BS = 24; CK = os.environ.get("CK", "/tmp/ft_ckpt.pt"); BEST = os.environ.get("BEST", "/tmp/ft_best_tail.pt"); DATA = os.environ.get("DATA", "train"); VAL = os.environ.get("VAL", "val")
Xtr, Ytr, _ = pickle.load(open(f"/tmp/ft_{DATA}.pkl", "rb")); Xv, Yv, _ = pickle.load(open(f"/tmp/ft_{VAL}.pkl", "rb"))
Ftr = torch.load(f"/tmp/ft_{DATA}_feats.pt")["feats"]; Fv = torch.load(f"/tmp/ft_{VAL}_feats.pt")["feats"]
tm = load_model(); tail = make_tail(tm)
if os.environ.get("INIT"): tail.load_state_dict(torch.load(os.environ["INIT"]))
for m in tail.modules():
    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
def lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
def decode(logp):  # greedy CTC on [T, C]
    idx = logp.argmax(-1).tolist(); out, prev = [], 0
    for i in idx:
        if i != 0 and i != prev: out.append(i)
        prev = i
    return out
def evaluate():
    tail.eval(); err = n = 0
    with torch.no_grad():
        keys = sorted(Fv, key=lambda i: Fv[i].shape[1])
        for s in range(0, len(keys), 32):
            b = keys[s:s + 32]; T0 = Fv[b[0]].shape[1]
            for t in set(Fv[i].shape[1] for i in b):
                bb = [i for i in b if Fv[i].shape[1] == t]
                out = tail(torch.stack([Fv[i] for i in bb]).float()[:, :, None, :])
                for j, i in enumerate(bb): err += lev(decode(out[j]), Yv[i]); n += len(Yv[i])
    tail.train()
    for m in tail.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
    return err / n
by_t = {}
for i in Ftr: by_t.setdefault(Ftr[i].shape[1], []).append(i)
steps_per_epoch = sum(math.ceil(len(v) / BS) for v in by_t.values()); total = EPOCHS * steps_per_epoch
params = [p for p in tail.parameters()]; opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True); step = ep = 0; best = 9.0; hist = []
if os.path.exists(CK):
    ck = torch.load(CK); tail.load_state_dict(ck["tail"]); opt.load_state_dict(ck["opt"]); step, ep, best, hist = ck["step"], ck["ep"], ck["best"], ck["hist"]
else:
    hist.append((0, evaluate())); print(f"epoch 0 (pretrained baseline): val CER {hist[0][1]:.4f}", flush=True)
t0 = time.time(); tail.train()
for m in tail.modules():
    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
while ep < EPOCHS:
    batches = []
    for t, ids in by_t.items():
        ids = ids[:]; random.shuffle(ids); batches += [ids[s:s + BS] for s in range(0, len(ids), BS)]
    random.shuffle(batches)
    if time.time() - t0 + 40 > BUDGET: print(f"-- pausing before epoch {ep+1}/{EPOCHS} (time budget)", flush=True); break
    tl = 0.0; nb = 0
    for bi in range(len(batches)):
        b = batches[bi]; lr = LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / total)))
        for g in opt.param_groups: g["lr"] = lr
        x = torch.stack([Ftr[i] for i in b]).float()[:, :, None, :]; T = x.shape[-1]
        out = tail(x); lp = out.clamp_min(1e-8).log().permute(1, 0, 2)
        tgt = torch.tensor([c for i in b for c in Ytr[i]]); tl_ = torch.tensor([len(Ytr[i]) for i in b]); il = torch.full((len(b),), T, dtype=torch.long)
        loss = ctc(lp, tgt, il, tl_); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        step += 1; tl += loss.item(); nb += 1
    ep += 1; cer = evaluate(); hist.append((ep, cer))
    if cer < best: best = cer; torch.save({k: v.clone() for k, v in tail.state_dict().items()}, BEST)
    torch.save({"tail": tail.state_dict(), "opt": opt.state_dict(), "step": step, "ep": ep, "best": best, "hist": hist, "bi": 0}, CK)
    print(f"epoch {ep}/{EPOCHS}: train loss {tl/max(nb,1):.3f}  val CER {cer:.4f}  (best {best:.4f})  [{time.time()-t0:.0f}s]", flush=True)
