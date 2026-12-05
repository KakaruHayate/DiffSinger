"""Attention / global-receptive-field analysis of the trained DiT acoustic model.

Experiments:
  1. Per-layer, per-timestep attention statistics (entropy, mean attention distance,
     diagonal / long-range mass, same-phoneme mass) -> heatmaps + curves.
  2. Attention distance profiles (which relative distances get attention mass) per layer.
  3. Full attention maps (head-averaged) for selected layers / timesteps.
  4. adaLN gate magnitudes per layer and timestep (which blocks are "open").

Usage:
    python _local_test/analyze_dit_attention.py \
        --ds _artifacts/var/yousa_norm/yousa_norm.ds \
        --exp 1205_dit_acoustic --out _artifacts/analysis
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

T_VALUES = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98]
MAP_STEPS = (0.4, 0.7, 0.98)
MAP_LAYERS = (0, 3, 7)


def build_infer(exp: str):
    from utils.hparams import set_hparams, hparams
    sys.argv = [sys.argv[0], '--exp_name', exp, '--infer']
    set_hparams(print_hparams=False)
    from inference.ds_acoustic import DiffSingerAcousticInfer
    return DiffSingerAcousticInfer(load_vocoder=False)


def to_batch(infer, param):
    batch = infer.preprocess_input(param, idx=0)
    return batch


def spk_embed_of(model, batch):
    from utils.hparams import hparams
    if not hparams['use_spk_id']:
        return None
    spk_mix_id = batch['spk_mix_id']
    spk_mix_value = batch['spk_mix_value']
    return torch.sum(
        model.fs2.spk_embed(spk_mix_id) * spk_mix_value.unsqueeze(3), dim=2
    )


def capture_pipeline(infer, batch):
    """Run one normal inference while capturing condition / aux mel / first step."""
    model = infer.model
    rec = {}

    orig_aux = model.aux_decoder.forward
    orig_vel = model.diffusion.velocity_fn.forward
    calls = []

    def aux_wrap(condition, infer=True):
        out = orig_aux(condition, infer=infer)
        rec.setdefault('aux_mel', out.detach())
        return out

    def vel_wrap(spec, step, cond, *args, **kwargs):
        calls.append((step.detach().clone(), spec.detach().clone(), cond.detach().clone()))
        return orig_vel(spec, step, cond, *args, **kwargs)

    model.aux_decoder.forward = aux_wrap
    model.diffusion.velocity_fn.forward = vel_wrap
    try:
        with torch.no_grad():
            mel = infer.forward_model(batch)
    finally:
        model.aux_decoder.forward = orig_aux
        model.diffusion.velocity_fn.forward = orig_vel

    rec['mel'] = mel.detach()
    step0, x0, cond = calls[0]
    rec['cond'] = cond
    rec['step0'] = step0
    rec['x0'] = x0
    rec['n_calls'] = len(calls)
    rec['steps'] = [float(s.reshape(-1)[0]) for s, _, _ in calls]
    # x0 = t_start * x_end + (1 - t_start) * noise  (shallow diffusion start)
    norm_spec = model.diffusion.norm_spec(rec['aux_mel']).transpose(-2, -1)
    if model.diffusion.num_feats == 1:
        norm_spec = norm_spec[:, None, :, :]
    rec['x_end'] = norm_spec.detach()
    t_start = rec['steps'][0] / model.diffusion.time_scale_factor
    rec['noise'] = (x0 - t_start * norm_spec) / (1.0 - t_start)
    rec['t_start'] = t_start
    return rec


def attention_stats(attn, ph_ids):
    """attn: [B, H, T, T] fp32, ph_ids: [T] int"""
    B, H, T, _ = attn.shape
    p = attn.float()
    ph_ids = ph_ids.to(p.device)
    idx = torch.arange(T, device=p.device)
    dist = (idx[:, None] - idx[None, :]).abs().float()
    logp = torch.log(p + 1e-9)
    entropy = -(p * logp).sum(-1) / np.log(T)  # [B,H,T]
    mean_dist = (p * dist).sum(-1)
    diag = (p * (dist <= 1)).sum(-1)
    far64 = (p * (dist >= 64)).sum(-1)
    far128 = (p * (dist >= 128)).sum(-1)
    same_ph = (ph_ids[:, None] == ph_ids[None, :]).float()
    same_ph_mass = (p * same_ph[None, None, :, :]).sum(-1)
    # relative-distance profile: attention mass by |i-j| buckets
    buckets = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 10 ** 9]
    profile = []
    for lo, hi in zip(buckets[:-1], buckets[1:]):
        m = (dist >= lo) & (dist < hi)
        profile.append((p * m).sum(-1).mean().item())
    return {
        'dist_profile': profile,
        'entropy': entropy.mean().item(),
        'mean_dist': mean_dist.mean().item(),
        'diag1': diag.mean().item(),
        'far64': far64.mean().item(),
        'far128': far128.mean().item(),
        'same_ph': same_ph_mass.mean().item(),
    }


class AttentionCapture:
    """Replace Attention.forward with a manual implementation that records stats."""

    def __init__(self, backbone, ph_ids, store_maps=True):
        self.backbone = backbone
        self.ph_ids = ph_ids
        self.store_maps = store_maps
        self.originals = {}
        self.records = []  # list of dict per layer
        self.maps = {}     # (layer, step) -> [T, T]

    def __enter__(self):
        for li, block in enumerate(self.backbone.transformer_blocks):
            attn = block.attn
            self.originals[li] = attn.forward
            attn.forward = self._make(attn, li)
        return self

    def __exit__(self, *exc):
        for li, block in enumerate(self.backbone.transformer_blocks):
            block.attn.forward = self.originals[li]
        return False

    def _make(self, attn, li):
        from modules.backbones.dit import apply_rotary_pos_emb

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
            out = torch.matmul(p.to(v.dtype), v)
            out = out.transpose(1, 2).reshape(bsz, seq_len, attn.inner_dim)
            stats = attention_stats(p, self.ph_ids)
            stats['layer'] = li
            stats['head_entropy_std'] = -(p * torch.log(p + 1e-9)).sum(-1).div(np.log(seq_len)).std().item()
            stats['seq_len'] = seq_len
            self.records.append(stats)
            if self.store_maps:
                key = (li, self.current_step)
                if li in MAP_LAYERS and self.current_step in MAP_STEPS:
                    self.maps[key] = p.mean(dim=1)[0].detach().cpu()
            return attn.to_out(out)

        return fwd

    current_step = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', type=pathlib.Path, required=True)
    ap.add_argument('--exp', type=str, default='1205_dit_acoustic')
    ap.add_argument('--out', type=pathlib.Path, default=ROOT / '_artifacts' / 'analysis')
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--spk', type=str, default='Yousa_Normal')
    ap.add_argument('--lang', type=str, default='zh')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    infer = build_infer(args.exp)
    params = json.loads(args.ds.read_text(encoding='utf8'))
    param = dict(params[0])
    param['spk_mix'] = {args.spk: 1.0}
    param['lang'] = args.lang
    batch = to_batch(infer, param)
    rec = capture_pipeline(infer, batch)
    model = infer.model
    backbone = model.diffusion.velocity_fn
    ph_ids = batch['mel2ph'][0].cpu().long()
    T = rec['x_end'].shape[-1]
    print(f'sample: {param.get("name")}  frames={T}  tokens={batch["tokens"].shape[1]}  '
          f'sampling_calls={rec["n_calls"]}  steps[:4]={rec["steps"][:4]}')

    diff = model.diffusion
    scale = diff.time_scale_factor

    all_stats = []
    all_gates = []
    for t in T_VALUES:
        t_val = t
        x_t = t * rec['x_end'] + (1.0 - t) * rec['noise']
        step = torch.tensor([t * scale], device=rec['x_end'].device)

        gate_records = []
        hooks = []
        for li, block in enumerate(backbone.transformer_blocks):
            def make_hook(li):
                def hook(module, inp, out):
                    mod = out
                    if mod.dim() == 2:
                        mod = mod.unsqueeze(1)
                    chunks = torch.split(mod, mod.shape[-1] // 6, dim=-1)
                    gate_msa, gate_mlp = chunks[2], chunks[5]
                    gate_records.append(dict(
                        layer=li, t=t_val,
                        gate_msa=gate_msa.float().pow(2).mean().sqrt().item(),
                        gate_mlp=gate_mlp.float().pow(2).mean().sqrt().item(),
                    ))
                return hook
            hooks.append(block.attn_norm.linear.register_forward_hook(make_hook(li)))

        cap = AttentionCapture(backbone, ph_ids)
        cap.current_step = t
        with cap:
            with torch.no_grad():
                _ = backbone(x_t, step, rec['cond'])
        for h in hooks:
            h.remove()
        for s in cap.records:
            s['t'] = t
        all_stats.extend(cap.records)
        all_gates.extend(gate_records)
        if t in MAP_STEPS:
            for li in MAP_LAYERS:
                if (li, t) in cap.maps:
                    np.save(args.out / f'attn_map_L{li}_t{t:.2f}.npy', cap.maps[(li, t)].numpy())
        print(f't={t:.2f}: mean_entropy={np.mean([s["entropy"] for s in cap.records]):.3f} '
              f'mean_dist={np.mean([s["mean_dist"] for s in cap.records]):.1f} '
              f'far64={np.mean([s["far64"] for s in cap.records]):.3f}')

    # ---------------- matrices for heatmaps ----------------
    n_layers = len(backbone.transformer_blocks)
    keys = ['entropy', 'mean_dist', 'diag1', 'far64', 'far128', 'same_ph']
    n_buckets = len(all_stats[0]['dist_profile'])
    M = {k: np.zeros((len(T_VALUES), n_layers)) for k in keys}
    P = np.zeros((len(T_VALUES), n_layers, n_buckets))
    for s in all_stats:
        ti = T_VALUES.index(s['t'])
        for k in keys:
            M[k][ti, s['layer']] = s[k]
        P[ti, s['layer']] = np.array(s['dist_profile'])
    np.savez(args.out / 'attention_stats.npz', T=np.array(T_VALUES), dist_profile=P, **M)

    G = {'gate_msa': np.zeros((len(T_VALUES), n_layers)), 'gate_mlp': np.zeros((len(T_VALUES), n_layers))}
    for g in all_gates:
        ti = T_VALUES.index(g['t'])
        G['gate_msa'][ti, g['layer']] = g['gate_msa']
        G['gate_mlp'][ti, g['layer']] = g['gate_mlp']
    np.savez(args.out / 'gate_stats.npz', T=np.array(T_VALUES), **G)

    # ---------------- plots ----------------
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, k in zip(axes.flat, keys):
        im = ax.imshow(M[k], aspect='auto', origin='lower')
        ax.set_xlabel('layer')
        ax.set_ylabel('flow t')
        ax.set_yticks(range(len(T_VALUES)))
        ax.set_yticklabels([f'{t:.2f}' for t in T_VALUES])
        ax.set_title(k)
        plt.colorbar(im, ax=ax)
    fig.suptitle(f'DiT attention statistics (frames={T})')
    fig.tight_layout()
    fig.savefig(args.out / 'attention_stats_heatmaps.png', dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, k in zip(axes.flat, ['entropy', 'mean_dist', 'far64', 'same_ph']):
        for ti, t in enumerate(T_VALUES):
            ax.plot(range(n_layers), M[k][ti], marker='o', label=f't={t:.2f}')
        ax.set_xlabel('layer')
        ax.set_ylabel(k)
        ax.set_title(k + ' vs layer')
        ax.grid(alpha=.3)
    axes.flat[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(args.out / 'attention_stats_vs_layer.png', dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for name, ax in zip(['gate_msa', 'gate_mlp'], axes):
        for ti, t in enumerate(T_VALUES):
            ax.plot(range(n_layers), G[name][ti], marker='o', label=f't={t:.2f}')
        ax.set_xlabel('layer')
        ax.set_ylabel('RMS gate')
        ax.set_title(f'adaLN {name}')
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(args.out / 'adaln_gates.png', dpi=130)
    plt.close(fig)

    # attention maps
    for li in MAP_LAYERS:
        for t in MAP_STEPS:
            f = args.out / f'attn_map_L{li}_t{t:.2f}.npy'
            if not f.exists():
                continue
            p = np.load(f)
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(p, aspect='auto', origin='lower', cmap='magma')
            ax.set_title(f'head-avg attention  layer {li}, t={t:.2f}')
            ax.set_xlabel('key frame')
            ax.set_ylabel('query frame')
            plt.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(args.out / f'attn_map_L{li}_t{t:.2f}.png', dpi=120)
            plt.close(fig)

    # distance profile per layer (mean over t)
    prof = P.mean(axis=0)  # [layer, bucket]
    bucket_labels = ['0', '1', '2-3', '4-7', '8-15', '16-31', '32-63', '64-127', '128-255', '>=256']
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(bucket_labels))
    for li in range(n_layers):
        ax.plot(x, prof[li], marker='o', label=f'L{li}')
    ax.set_xticks(x)
    ax.set_xticklabels(bucket_labels)
    ax.set_xlabel('attention distance |i-j| (frames)')
    ax.set_ylabel('attention mass')
    ax.set_title('Attention distance profile per layer (mean over t)')
    ax.grid(alpha=.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(args.out / 'attention_distance_profile.png', dpi=130)
    plt.close(fig)
    np.save(args.out / 'dist_profile.npy', prof)
    print('saved to', args.out)


if __name__ == '__main__':
    main()
