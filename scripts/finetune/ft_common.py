import torch, onnx, warnings, numpy as np
warnings.filterwarnings("ignore")
from onnx2torch import convert
CUT = "squeeze_0"          # pooled backbone feature [N, 480, 1, T]; everything after it is the trainable "tail"
def load_model(path="/tmp/arm/arabic_pp-ocrv5_mobile_rec.onnx"):
    return convert(onnx.load(path)).eval()
def make_tail(tm, cut=CUT):
    """GraphModule computing the rest of the network from the cut activation (shares parameters with tm)."""
    nodes = list(tm.graph.nodes); idx = {n: i for i, n in enumerate(nodes)}
    k = [n.name for n in nodes].index(cut); g = torch.fx.Graph(); env = {}
    ph = g.placeholder("feat")
    def ensure(n):
        if n in env: return env[n]
        if n.name == cut: env[n] = ph; return ph
        if n.op == "get_attr": env[n] = g.node_copy(n, ensure); return env[n]
        if idx[n] <= k and n.op in ("call_module", "call_function", "call_method"):
            # a constant computed from constants only (no data dependence on the input)
            env[n] = g.node_copy(n, ensure); return env[n]
        raise RuntimeError(f"tail depends on {n.name}")
    for n in nodes[k + 1:]:
        if n.op == "output": g.output(ensure(n.args[0])); continue
        env[n] = g.node_copy(n, ensure)
    return torch.fx.GraphModule(tm, g)
def features(tm, x):
    """backbone feature at the cut for input x [N,3,48,W]"""
    out = {}
    node = next(n for n in tm.graph.nodes if n.name == CUT)
    mod = dict(tm.named_modules())[node.target]
    h = mod.register_forward_hook(lambda m, i, o: out.__setitem__("f", o))
    with torch.no_grad(): full = tm(x)
    h.remove(); return out["f"], full
