"""Trace/export the three DiT backbones to ONNX and check dynamic frame counts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import onnxruntime as ort
import torch

from utils.hparams import set_hparams, hparams

CASES = [
    ('acoustic', 'configs/dit_acoustic.yaml', 128, 1),
    ('pitch', 'configs/dit_pitch.yaml', 64, 1),
    ('variance', 'configs/dit_variance.yaml', 24, 3),
]

OUT = Path(__file__).resolve().parent / '_onnx'
OUT.mkdir(exist_ok=True)

for name, config, in_dims, n_feats in CASES:
    set_hparams(config=config, exp_name='', print_hparams=False)
    import modules.compat as compat
    from modules.backbones import build_backbone

    if name == 'acoustic':
        backbone_type = compat.get_backbone_type(hparams)
        backbone_args = compat.get_backbone_args(hparams, backbone_type)
    else:
        key = 'pitch_prediction_args' if name == 'pitch' else 'variances_prediction_args'
        nested = hparams[key]
        backbone_type = compat.get_backbone_type(hparams, nested_config=nested)
        backbone_args = compat.get_backbone_args(nested, backbone_type=backbone_type)
    print('=' * 60)
    print(name, backbone_type, backbone_args)

    bb = build_backbone(in_dims, n_feats, backbone_type, backbone_args).eval()
    print('backbone params: %.3f M' % (sum(p.numel() for p in bb.parameters()) / 1e6))

    torch.manual_seed(0)
    dummy = (torch.randn(1, n_feats, in_dims, 10),
             torch.rand(1) * 1000,
             torch.randn(1, hparams['hidden_size'], 10))
    with torch.no_grad():
        traced = torch.jit.trace(bb, dummy)
        path = OUT / f'{name}_backbone.onnx'
        torch.onnx.export(
            traced, dummy, path,
            input_names=['spec', 'step', 'cond'], output_names=['out'],
            dynamic_axes={'spec': {3: 'n_frames'}, 'cond': {2: 'n_frames'},
                          'out': {3: 'n_frames'}},
            opset_version=17, dynamo=False
        )
    sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    ok = True
    for T in (10, 37, 3):
        x = torch.randn(1, n_feats, in_dims, T)
        t = torch.rand(1) * 1000
        c = torch.randn(1, hparams['hidden_size'], T)
        with torch.no_grad():
            ref = bb(x, t, c).numpy()
        got = sess.run(None, {'spec': x.numpy(), 'step': t.numpy(), 'cond': c.numpy()})[0]
        diff = np.abs(got - ref).max()
        print(f'  T={T:3d} eager{tuple(ref.shape)} onnx{tuple(got.shape)} max|diff|={diff:.3e}')
        ok = ok and diff < 1e-4
    print('  ONNX dynamic-T check:', 'PASS' if ok else 'FAIL')
