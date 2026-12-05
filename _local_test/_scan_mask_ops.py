import glob, onnx
from onnx import helper

MASKISH = {"Where", "Greater", "Less", "Equal", "Cast", "Not", "And", "Or", "MaskedFill", "NonZero"}

def walk(graph, path, out):
    for n in graph.node:
        if n.op_type in MASKISH or "mask" in (n.name or "").lower():
            out.append((path, n.op_type, n.name, list(n.input), list(n.output)))
        for attr in n.attribute:
            v = helper.get_attribute_value(attr)
            if isinstance(v, onnx.GraphProto):
                walk(v, f"{path}/{n.op_type}:{n.name or '?'}", out)

for f in sorted(glob.glob("artifacts/_onnx_test4/*/*.onnx")):
    m = onnx.load(f)
    out = []
    walk(m.graph, "TOP", out)
    print("=" * 100)
    print(f.split("\\")[-1], f"({len(out)} mask-ish nodes at top or directly nested)")
    print("  graph inputs:", [i.name for i in m.graph.input])
    # summarize by path
    from collections import Counter
    c = Counter((p, op) for p, op, *_ in out)
    for (p, op), n in c.items():
        print(f"    {p:60s} {op:8s} x{n}")
