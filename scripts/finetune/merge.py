import pickle, torch
def load(name):
    X, Y, T = pickle.load(open(f"/tmp/ft_{name}.pkl", "rb")); F = torch.load(f"/tmp/ft_{name}_feats.pt")["feats"]; return X, Y, T, F
def merge(parts, out, drop_latin):
    X2, Y2, T2, F2 = [], [], [], {}
    for name, filt in parts:
        X, Y, T, F = load(name); kept = 0
        for i in range(len(X)):
            if filt and any(c.isascii() and c.isalpha() for c in T[i]): continue   # these were rendered with missing-glyph boxes
            F2[len(X2)] = F[i]; X2.append(X[i]); Y2.append(Y[i]); T2.append(T[i]); kept += 1
        print(f"  {name}: kept {kept}/{len(X)}")
    pickle.dump((X2, Y2, T2), open(f"/tmp/ft_{out}.pkl", "wb")); torch.save({"feats": F2, "done": set(F2)}, f"/tmp/ft_{out}_feats.pt"); print(out, len(X2))
merge([("train", True), ("new", False)], "trainall", True)
merge([("val", True), ("val2", False)], "valall", True)
