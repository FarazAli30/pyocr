import sys, torch, numpy as np, onnxruntime as ort, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/ft")
from ft_common import *
tm = load_model(); make_tail(tm).load_state_dict(torch.load(sys.argv[1])); tm.eval()
dummy = torch.randn(1, 3, 48, 240)
torch.onnx.export(tm, dummy, sys.argv[2], input_names=["x"], output_names=["out"], opset_version=17, dynamo=False,
                  dynamic_axes={"x": {0: "N", 3: "W"}, "out": {0: "N", 1: "T"}})
sess = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"])
for N, W in ((1, 96), (1, 240), (2, 336), (3, 160), (1, 392)):
    x = torch.randn(N, 3, 48, W)
    with torch.no_grad(): ref = tm(x).numpy()
    got = sess.run(None, {"x": x.numpy()})[0]
    print(f"N={N} W={W}: torch {ref.shape} onnx {got.shape} max|diff|={np.abs(ref-got).max():.2e}")
