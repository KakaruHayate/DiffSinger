"""Effective receptive field: DiT (global attention) vs LYNXNet2 (local conv).

Perturb a single normalized-mel frame of the diffusion input and measure how much
the predicted velocity changes at every other frame. A local conv stack decays
quickly with distance; a global-attention backbone should keep non-negligible
response across the whole sequence.

Usage:
    python _local_test/analyze_receptive_field.py --ds _artifacts/var/yousa_norm/yousa_norm.ds \
        --out _artifacts/analysis/receptive_field
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

T_VALUES = [0.4, 0.7, 0.98]
DELTA = 1.0


def load_exp(exp):
    from utils.hparams import set_hparams
    sys.argv = [sys.argv[0], '--exp_name', exp, '--infer']
    set_hparams(print_hparams=False)
    from inference.ds_acoustic import DiffSingerAcousticInfer
    return DiffSingerAcousticInfer(load_vocoder=False)


def prep(infer, param, device='cuda'):
    model = infer.model
    batch = infer.preprocess_input(param, idx=0)
    rec = {}
    aux_out = {}
    orig_aux = model.aux_decoder.forward

    def aux_wrap(condition, infer=True):
        out = orig_aux(condition, infer=infer)
        aux_out['mel'] = out.detach()
        return out

    model.aux_decoder.forward = aux_wrap
    try:
        with torch.no_grad():
            infer.forward_model(batch)
    finally:
        model.aux_decoder.forward = orig_aux

    src = aux_out['mel'].to(device)
    norm = model.diffusion.norm_spec(src).transpose(-2, -1)
    if model.diffusion.num_feats == 1:
        norm = norm[:, None, :, :]
    torch.manual_seed(0)
    noise = torch.randn_like(norm)
    return norm, noise


def response_curve(velocity_fn, x_t, cond, t_scaled, j0, delta=DELTA):
    with torch.no_grad():
        base = velocity_fn(x_t, t_scaled, cond)
        x_pert = x_t.clone()
        x_pert[..., j0] += delta
        pert = velocity_fn(x_pert, t_scaled, cond)
    d = (pert - base).abs()  # [B, 1, M, T]
    d = d.mean(dim=(0, 1, 2))  # [T] mean over batch/channels
    return d.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', type=pathlib.Path, required=True)
    ap.add_argument('--spk', type=str, default='Yousa_Normal')
    ap.add_argument('--lang', type=str, default='zh')
    ap.add_argument('--out', type=pathlib.Path, default=ROOT / '_artifacts' / 'analysis' / 'receptive_field')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    params = json.loads(args.ds.read_text(encoding='utf8'))
    param = dict(params[0])
    param['spk_mix'] = {args.spk: 1.0}
    param['lang'] = args.lang

    curves = {}
    for exp, label in (('1205_dit_acoustic', 'DiT'), ('1115_acoustic', 'LYNXNet2')):
        print(f'=== {label} ({exp}) ===')
        infer = load_exp(exp)
        norm, noise = prep(infer, param)
        cond = _capture_cond(infer, param, norm, noise, None)
        T = norm.shape[-1]
        j0 = T // 2
        print(f'frames={T}, perturb frame={j0}')
        for t in T_VALUES:
            x_t = t * norm + (1.0 - t) * noise
            step = torch.tensor([t * infer.model.diffusion.time_scale_factor], device=norm.device)
            d = response_curve(infer.model.diffusion.velocity_fn, x_t, cond, step, j0)
            dist = np.abs(np.arange(T) - j0)
            # radial average by distance
            maxd = min(T - 1, 200)
            radial = np.zeros(maxd + 1)
            for k in range(maxd + 1):
                mask = dist == k
                if mask.any():
                    radial[k] = d[mask].mean()
            curves.setdefault(label, {})[t] = radial / max(radial[0], 1e-12)
            peak = d[j0]
            half = np.where(radial < 0.5 * max(radial[0], 1e-12))[0]
            print(f'  t={t:.2f}: |delta|@j0={peak:.3g}, radial response: '
                  f'1f={radial[1]:.2e}, 8f={radial[8]:.2e}, 32f={radial[32]:.2e}, '
                  f'128f={radial[128]:.2e}, half-decay dist={int(half[0]) if len(half) else ">200"}')
        del infer
        torch.cuda.empty_cache()

    np.savez(args.out / 'rf_curves.npz', **{f'{k}_t{t}': v for k, d in curves.items() for t, v in d.items()})
    fig, axes = plt.subplots(1, len(T_VALUES), figsize=(5 * len(T_VALUES), 4))
    for ax, t in zip(axes, T_VALUES):
        for label in curves:
            ax.semilogy(np.arange(len(curves[label][t])), np.maximum(curves[label][t], 1e-8),
                        label=label, lw=1.5)
        ax.set_title(f'response vs distance (t={t:.2f})')
        ax.set_xlabel('frame distance from perturbation')
        ax.set_ylabel('relative |delta velocity|')
        ax.grid(alpha=.3, which='both')
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / 'receptive_field.png', dpi=130)
    plt.close(fig)
    print('saved', args.out / 'receptive_field.png')


def _capture_cond(infer, param, norm, noise, t):
    """condition is constant across steps; capture it from one normal run."""
    model = infer.model
    holder = {}
    orig = model.diffusion.velocity_fn.forward

    def wrap(spec, step, cond, *a, **k):
        holder.setdefault('cond', cond.detach())
        return orig(spec, step, cond, *a, **k)

    model.diffusion.velocity_fn.forward = wrap
    batch = infer.preprocess_input(param, idx=0)
    try:
        with torch.no_grad():
            infer.forward_model(batch)
    finally:
        model.diffusion.velocity_fn.forward = orig
    return holder['cond']


if __name__ == '__main__':
    main()
