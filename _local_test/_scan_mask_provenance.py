import onnx
from onnx import helper

def summarize(f):
    m = onnx.load(f)
    print("=" * 110)
    print(f.split("\\")[-1])
    print("  inputs:", [i.name for i in m.graph.input])
    def walk(graph, path, rows):
        for n in graph.node:
            has_sub = [a for a in n.attribute if isinstance(helper.get_attribute_value(a), onnx.GraphProto)]
            if n.op_type in {"Where", "Greater", "Less", "Equal", "And", "Not"}:
                rows.append((path, n.op_type, n.name, list(n.input)[:2]))
            for a in has_sub:
                walk(helper.get_attribute_value(a), f"{path}/{n.op_type}", rows)
    rows = []
    walk(m.graph, "TOP", rows)
    for p, op, name, ins in rows:
        print(f"  [{p:6s}] {op:8s} {name:75s} in={ins}")

summarize("artifacts/_onnx_test4/acoustic/_onnx_dummy_acoustic.onnx")
summarize("artifacts/_onnx_test4/pitch/_onnx_dummy_pitch.pitch.onnx")
