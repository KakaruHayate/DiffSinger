"""Causal intervention on DiT attention: does the long-range attention mass matter?

We replace each layer's attention with a manual implementation, optionally masking
(or redirecting) attention probabilities for a chosen distance band / layer set /
sampling-step range, then run the full 20-step reflow sampling and measure how the
final mel changes. Controls:
  - random masking with the same per-row key count (isolates "dropping mass" from
    "dropping long-range mass")
  - near-band masking (local context removed)
  - very-far masking
  - only-self masking (positive control; must hurt a lot)

Usage:
    python _local_test/intervene_attention.py --ds _artifacts/var/yousa_norm/yousa_norm.ds \
        --out _artifacts/analysis/intervention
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

from modules.backbones.dit import apply_rotary_pos_emb

SEED = 1234
VOCAB_BAND = (64, 256)   # frames -> ~1.5-3.0 s at 44.1kHz/hop512
DEEP_LAYERS = (5, 6, 7)
SHALLOW_LAYERS = (0, 1, 2)


class Interventions:
    """Mutable config + statistics container, read by the patched Attention.forward."""

    def __init__(self):
        self.enabled = False
        self.layers = None          # iterable of layer indices
        self.band = None            # (lo, hi) of |i-j|
        self.mode = 'mask'          # mask | redirect | random | self_only
        self.step_range = None      # (lo, hi) inclusive step index range
        self.step_idx = -1
        self.topk = 3
        self.removed_mass = []
        self.masked_frac = []

    def reset(self, layers, band, mode='mask', step_range=None, topk=3):
        self.enabled = True
        self.layers = set(layers)
        self.band = band
        self.mode = mode
        self.step_range = step_range
        self.topk = topk
        self.step_idx = -1
        self.removed_mass = []
        self.masked_frac = []


def patched_attention(attn, layer_idx, interv: Interventions):
    def fwd(x, rope=None, attn_mask=None):
        bsz, seq_len, _ = x.shape
        q = attn.to_q(x).view(bsz, seq_len, attn.num_heads, attn.dim_head).transpose(1, 2)
        k = attn.to_k(x).view(bsz, seq_len, attn.num_heads, attn.dim_head).transpose(1, 2)
        v = attn.to_v(x).view(bsz, seq_len, attn.num_heads, attn.dim_head).transpose(1, 2)
        if attn.q_norm is not None:
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        if rope is not None:
            cos, sin = rope
            q = apply_rotary_pos_emb(q, cos, sin)
            k = apply_rotary_pos_emb(k, cos, sin)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * attn.scale
        p = torch.softmax(scores, dim=-1)

        apply_here = (
            interv.enabled
            and layer_idx in interv.layers
            and (interv.step_range is None
                 or interv.step_range[0] <= interv.step_idx <= interv.step_range[1])
        )
        if apply_here:
            idx = torch.arange(seq_len, device=p.device)
            dist = (idx[:, None] - idx[None, :]).abs()
            lo, hi = interv.band
            band_mask = (dist >= lo) & (dist < hi)
            band_mask = band_mask[None, None, :, :]
            if interv.mode in ('mask', 'self_only'):
                removed = (p * band_mask).sum(-1)
                interv.removed_mass.append(removed.mean().item())
                interv.masked_frac.append(band_mask.float().mean().item())
                p = p.masked_fill(band_mask, 0.0)
            elif interv.mode == 'redirect':
                # move the band's mass onto the self position
                band_mass = (p * band_mask).sum(-1, keepdim=True)
                interv.removed_mass.append(band_mass.mean().item())
                p = p.masked_fill(band_mask, 0.0)
                eye = torch.eye(seq_len, device=p.device)[None, None, :, :]
                p = p + eye * band_mass
            elif interv.mode in ('topk', 'topk_random'):
                k = int(interv.topk)
                if interv.mode == 'topk':
                    key = p.masked_fill(~band_mask, -1.0)          # band keys by attention
                else:
                    key = torch.rand(p.shape, device=p.device)
                    key = key.masked_fill(~band_mask.expand_as(key), -1.0)
                # descending rank: rank 0 = the key this query attends to most
                rank = key.argsort(-1, descending=True).argsort(-1, descending=True)
                mask = (rank < k) & band_mask.expand_as(p)
                removed = (p * mask).sum(-1)
                interv.removed_mass.append(removed.mean().item())
                interv.masked_frac.append(mask.float().mean().item())
                p = p.masked_fill(mask, 0.0)
            elif interv.mode == 'random':
                # mask the same number of *random* keys per query row (vectorized):
                # rank the band keys by random score and take the lowest `n` per row.
                n = band_mask.sum(-1)                                  # [B,H,T,1]
                rnd = torch.rand(p.shape, device=p.device)
                rnd = rnd.masked_fill(~band_mask.expand_as(rnd), 1e9)  # non-band sorts last
                rank = rnd.argsort(-1).argsort(-1)                     # dense rank, 0 = first
                mask = (rank < n).expand_as(p)
                removed = (p * mask).sum(-1)
                interv.removed_mass.append(removed.mean().item())
                interv.masked_frac.append(mask.float().mean().item())
                p = p.masked_fill(mask, 0.0)
            # renormalize
            p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)

        out = torch.matmul(p.to(v.dtype), v)
        out = out.transpose(1, 2).reshape(bsz, seq_len, attn.inner_dim)
        return attn.to_out(out)

    return fwd


def build_infer(exp):
    from utils.hparams import set_hparams
    sys.argv = [sys.argv[0], '--exp_name', exp, '--infer']
    set_hparams(print_hparams=False)
    from inference.ds_acoustic import DiffSingerAcousticInfer
    return DiffSingerAcousticInfer(load_vocoder=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', type=pathlib.Path, required=True)
    ap.add_argument('--spk', type=str, default='Yousa_Normal')
    ap.add_argument('--lang', type=str, default='zh')
    ap.add_argument('--exp', type=str, default='1205_dit_acoustic')
    ap.add_argument('--out', type=pathlib.Path, default=ROOT / '_artifacts' / 'analysis' / 'intervention')
    ap.add_argument('--suite', type=str, default='band', choices=['band', 'topk'])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    params = json.loads(args.ds.read_text(encoding='utf8'))
    param = dict(params[0])
    param['spk_mix'] = {args.spk: 1.0}
    param['lang'] = args.lang

    infer = build_infer(args.exp)
    batch = infer.preprocess_input(param, idx=0)
    model = infer.model
    backbone = model.diffusion.velocity_fn
    T = batch['mel2ph'].shape[1]
    print(f'sample={param.get("name")} frames={T}')

    # patch attention everywhere; a run config decides whether to intervene
    interv = Interventions()
    originals = {}
    for li, block in enumerate(backbone.transformer_blocks):
        originals[li] = block.attn.forward
        block.attn.forward = patched_attention(block.attn, li, interv)

    # patch velocity_fn to count sampling steps
    orig_vel = backbone.forward

    def vel_count(spec, step, cond, *a, **k):
        interv.step_idx += 1
        return orig_vel(spec, step, cond, *a, **k)

    backbone.forward = vel_count

    def run(tag, layers=None, band=None, mode='mask', step_range=None, seed=SEED, topk=3):
        torch.manual_seed(seed)
        if layers is None:
            interv.enabled = False
            interv.step_idx = -1
        else:
            interv.reset(layers, band, mode=mode, step_range=step_range, topk=topk)
        with torch.no_grad():
            mel = infer.forward_model(batch).float().cpu()
        stats = dict(
            tag=tag,
            masked_frac=float(np.mean(interv.masked_frac)) if interv.masked_frac else 0.0,
            removed_mass=float(np.mean(interv.removed_mass)) if interv.removed_mass else 0.0,
        )
        interv.enabled = False
        return mel, stats

    # reference with the same manual attention (patched, no intervention)
    mel_ref, _ = run('manual_no_intervention')
    # true SDPA reference (restore originals briefly)
    for li, block in enumerate(backbone.transformer_blocks):
        block.attn.forward = originals[li]
    torch.manual_seed(SEED)
    with torch.no_grad():
        mel_sdpa = infer.forward_model(batch).float().cpu()
    for li, block in enumerate(backbone.transformer_blocks):
        block.attn.forward = patched_attention(block.attn, li, interv)

    print(f'manual-vs-SDPA reference max|diff| = {(mel_ref - mel_sdpa).abs().max().item():.3e}')
    mel_ref = mel_sdpa  # use the production path as reference

    band_variants = [
        ('deep_far_allsteps', DEEP_LAYERS, VOCAB_BAND, 'mask', None),
        ('deep_far_early', DEEP_LAYERS, VOCAB_BAND, 'mask', (0, 4)),
        ('deep_far_late', DEEP_LAYERS, VOCAB_BAND, 'mask', (15, 19)),
        ('deep_near', DEEP_LAYERS, (0, 8), 'mask', None),
        ('deep_random', DEEP_LAYERS, VOCAB_BAND, 'random', None),
        ('deep_veryfar', DEEP_LAYERS, (256, 10 ** 9), 'mask', None),
        ('deep_far_redirect', DEEP_LAYERS, VOCAB_BAND, 'redirect', None),
        ('shallow_far', SHALLOW_LAYERS, VOCAB_BAND, 'mask', None),
        ('all_far', tuple(range(8)), VOCAB_BAND, 'mask', None),
        ('all_only_self', tuple(range(8)), (1, 10 ** 9), 'mask', None),
    ]
    topk_variants = [
        ('deep_topfar_k3', DEEP_LAYERS, VOCAB_BAND, 'topk', None, 3),
        ('deep_topfar_k10', DEEP_LAYERS, VOCAB_BAND, 'topk', None, 10),
        ('deep_topfar_rand_k3', DEEP_LAYERS, VOCAB_BAND, 'topk_random', None, 3),
        ('deep_topnear_k3', DEEP_LAYERS, (0, 8), 'topk', None, 3),
        ('shallow_topfar_k3', SHALLOW_LAYERS, VOCAB_BAND, 'topk', None, 3),
        ('all_topfar_k3', tuple(range(8)), VOCAB_BAND, 'topk', None, 3),
    ]
    variants = band_variants if args.suite == 'band' else [
        (v[0], v[1], v[2], v[3], v[4]) for v in topk_variants
    ]
    variant_topk = {v[0]: v[5] for v in topk_variants}

    results = []
    mels = {}
    for tag, layers, band, mode, step_range in variants:
        mel, stats = run(tag, layers, band, mode=mode, step_range=step_range,
                          topk=variant_topk.get(tag, 3))
        mels[tag] = mel
        d = (mel - mel_ref).abs()
        results.append(dict(
            **stats,
            mean_abs=float(d.mean()),
            max_abs=float(d.max()),
            corr=float(np.corrcoef(mel.ravel(), mel_ref.ravel())[0, 1]),
            frame_profile=d.mean(dim=-1)[0].numpy().tolist(),
        ))
        print(f'{tag:22s} masked={stats["masked_frac"]:.3f} removed_mass={stats["removed_mass"]:.3f} '
              f'mean|dmel|={results[-1]["mean_abs"]:.4f} max={results[-1]["max_abs"]:.3f} '
              f'corr={results[-1]["corr"]:.5f}')

    # ranking figure
    fig, ax = plt.subplots(figsize=(11, 5))
    tags = [r['tag'] for r in results]
    vals = [r['mean_abs'] for r in results]
    order = np.argsort(vals)
    ax.barh([tags[i] for i in order], [vals[i] for i in order], color='C0')
    ax.set_xscale('log')
    ax.set_xlabel('mean |mel difference| vs reference')
    ax.set_title('Attention intervention -> output change (log scale)')
    ax.grid(alpha=.3, axis='x')
    fig.tight_layout()
    fig.savefig(args.out / 'intervention_ranking.png', dpi=130)
    plt.close(fig)

    # mel diff heatmaps
    for tag in ('deep_far_allsteps', 'deep_near', 'deep_random', 'all_only_self'):
        if tag not in mels:
            continue
        d = (mels[tag] - mel_ref).abs()[0].numpy()
        fig, ax = plt.subplots(figsize=(11, 4))
        im = ax.imshow(d.T, aspect='auto', origin='lower', cmap='magma')
        ax.set_title(f'|mel difference|, {tag}')
        ax.set_xlabel('frame')
        ax.set_ylabel('mel bin')
        plt.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(args.out / f'meldiff_{tag}.png', dpi=120)
        plt.close(fig)

    # frame profiles
    fig, ax = plt.subplots(figsize=(12, 4))
    for r in results:
        if r['tag'] in ('deep_far_allsteps', 'deep_near', 'deep_random', 'deep_veryfar',
                        'deep_far_redirect', 'all_only_self'):
            ax.plot(r['frame_profile'], label=r['tag'], lw=1.2)
    ax.set_xlabel('frame')
    ax.set_ylabel('mean |mel diff|')
    ax.set_title('Temporal profile of the intervention effect')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(args.out / 'intervention_frame_profile.png', dpi=130)
    plt.close(fig)

    with open(args.out / 'intervention_results.json', 'w', encoding='utf8') as f:
        json.dump([{k: v for k, v in r.items() if k != 'frame_profile'} for r in results], f, indent=2)

    # restore patches
    for li, block in enumerate(backbone.transformer_blocks):
        block.attn.forward = originals[li]
    backbone.forward = orig_vel
    print('saved', args.out)


if __name__ == '__main__':
    main()
