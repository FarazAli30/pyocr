import sys, os, time, pickle, torch, numpy as np
sys.path.insert(0, "/home/claude/ft")
from ft_common import *
torch.set_num_threads(1)
name, budget = sys.argv[1], float(sys.argv[2])
X, Y, T = pickle.load(open(f"/tmp/ft_{name}.pkl", "rb"))
out = f"/tmp/ft_{name}_feats.pt"; state = torch.load(out) if os.path.exists(out) else {"done": set(), "feats": {}}
tm = load_model()
def pad8(a):  # right-pad with white to a multiple of 8 so that T = W/8 exactly
    w = a.shape[1]; w2 = (w + 7) // 8 * 8
    return a if w2 == w else np.concatenate([a, np.full((48, w2 - w), 255, np.uint8)], 1)
order = sorted(range(len(X)), key=lambda i: pad8(X[i]).shape[1]); t0 = time.time(); n = 0
buckets = {}
for i in order:
    if i in state["done"]: continue
    buckets.setdefault(pad8(X[i]).shape[1], []).append(i)
for w, ids in buckets.items():
    for s in range(0, len(ids), 16):
        if time.time() - t0 > budget: break
        b = ids[s:s + 16]
        x = torch.from_numpy(np.stack([pad8(X[i]) for i in b])).float()
        x = ((x / 255.0 - 0.5) / 0.5)[:, None].repeat(1, 3, 1, 1)
        f, _ = features(tm, x)
        for j, i in enumerate(b): state["feats"][i] = f[j, :, 0, :].half().clone(); state["done"].add(i)
        n += len(b)
    else: continue
    break
torch.save(state, out); print(f"{name}: extracted {n} this call, total {len(state['done'])}/{len(X)}  ({time.time()-t0:.0f}s)")
