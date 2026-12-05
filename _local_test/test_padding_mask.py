"""Padding-mask correctness test for the DiT backbone.

The key property of a correct padding mask: appending arbitrary junk frames to
the tail of a sequence must NOT change the predictions of the valid frames.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from utils.hparams import hparams

hparams['hidden_size'] = 384

from modules.backbones.dit import DiT


def main():
    torch.manual_seed(0)
    bb = DiT(
        128, 1, num_layers=2, num_channels=64, num_heads=8, dim_head=8,
        use_conditioner_cache=True, gradient_checkpointing=False,
    ).eval()
    # The DiT is zero-initialized (adaLN gates and output projection are zero, so a
    # fresh model is an identity/zero mapping). Randomize the weights so the test
    # actually exercises attention and the conv position embedding.
    with torch.no_grad():
        for p in bb.parameters():
            if p.requires_grad:
                p.normal_(0.0, 0.05)

    B, T_valid, T_long = 2, 30, 48
    spec_a = torch.randn(B, 1, 128, T_long)
    spec_b = spec_a.clone()
    spec_b[:, :, :, T_valid:] = torch.randn(B, 1, 128, T_long - T_valid)  # different padded content
    step = torch.rand(B, 1) * 1000
    cond = torch.randn(B, 384, T_long)
    keep = torch.zeros(B, T_long, dtype=torch.bool)
    keep[:, :T_valid] = True

    with torch.no_grad():
        # masked: valid prefix must be invariant to the padding content
        y_a = bb(spec_a, step, cond, padding_mask=keep)
        y_b = bb(spec_b, step, cond, padding_mask=keep)
        diff_masked = (y_a[..., :T_valid] - y_b[..., :T_valid]).abs().max().item()

        # control: without the mask the junk tail must leak into the valid frames
        y_an = bb(spec_a, step, cond)
        y_bn = bb(spec_b, step, cond)
        diff_unmasked = (y_an[..., :T_valid] - y_bn[..., :T_valid]).abs().max().item()

        # dual timestep + padding mask together must not crash / NaN
        step2 = torch.rand(B, 1) * 1000
        dual = torch.rand(B, T_long) < 0.25
        y_dual = bb(spec_a, step, cond, diffusion_step_2=step2, mask=dual, padding_mask=keep)

    print(f'valid-frame diff with padding mask : {diff_masked:.3e}  (expect ~0)')
    print(f'valid-frame diff without mask      : {diff_unmasked:.3e}  (expect >> 0, control)')
    print(f'dual-timestep + padding mask finite: {torch.isfinite(y_dual).all().item()}')

    ok = diff_masked < 1e-6 and diff_unmasked > 1e-4 and torch.isfinite(y_dual).all()
    print('PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
