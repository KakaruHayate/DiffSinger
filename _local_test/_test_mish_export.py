import torch, torch.nn as nn, onnx, numpy as np, onnxruntime as ort
import torch.nn.functional as F

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.mish = nn.Mish()
    def forward(self, x):
        return self.mish(x) * 2.0 + 1.0

m = M().eval()
x = torch.randn(1, 4, 10)

for mode in ("traced", "scripted"):
    for opset in (17, 18):
        if mode == "traced":
            mod = torch.jit.trace(m, (x,))
        else:
            mod = torch.jit.script(m)
        path = f"_local_test/mish_{mode}_{opset}.onnx"
        try:
            torch.onnx.export(mod, (x,), path, input_names=["x"], output_names=["y"],
                              opset_version=opset, dynamo=False)
            gm = onnx.load(path)
            ops = sorted({n.op_type for n in gm.graph.node})
            try:
                onnx.checker.check_model(gm)
                checker = "OK"
            except Exception as e:
                checker = f"FAILED: {str(e)[:120]}"
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            got = sess.run(None, {"x": x.numpy()})[0]
            ref = m(x).detach().numpy()
            diff = np.abs(got - ref).max()
            print(f"{mode:8s} opset={opset}: ops={ops} checker={checker} ort_diff={diff:.2e}")
        except Exception as e:
            print(f"{mode:8s} opset={opset}: EXPORT FAILED: {type(e).__name__}: {str(e)[:200]}")
