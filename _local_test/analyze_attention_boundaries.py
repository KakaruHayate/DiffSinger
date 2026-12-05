"""Does DiT attention align with musical structure (note onsets / rests / notes)?

For each layer / timestep we compute:
  - attention mass landing on note-onset frames vs chance,
  - same-note attention mass (vs same-phoneme),
  - attention mass on rest/silence frames (SP/AP) vs chance,
  - attention-weighted distance to the nearest note onset (enrichment vs baseline).

Usage:
    python _local_test/analyze_attention_boundaries.py \
        --ds _artifacts/var/yousa_norm/yousa_norm.ds --spk Yousa_Normal \
        --out _artifacts/analysis/boundaries/yousa_norm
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

T_VALUES = [0.4, 0.7, 0.98]
REST_PHONEMES = {'SP', 'AP', 'sp', 'ap'}


def build_infer(exp):
    from utils.hparams import set_hparams
    sys.argv = [sys.argv[0], '--exp_name', exp, '--infer']
    set_hparams(print_hparams=False)
    from inference.ds_acoustic import DiffSingerAcousticInfer
    return DiffSingerAcousticInfer(load_vocoder=False)


def frame_ids(param, timestep, n_frames):
    """Return (mel2note, note_onsets, rest_mask) at the acoustic frame grid."""
    from utils.binarizer_utils import dur_sec_to_frames
    from modules.fastspeech.tts_modules import LengthRegulator

    # note grid (LengthRegulator gives 1-based note ids)
    note_dur = caveat_durations(param['note_dur'].split())
    note_frames = dur_sec_to_frames(np.array(note_dur, np.float32), timestep)
    mel2note = LengthRegulator()(torch.LongTensor(note_frames)[None])[0].numpy()
    mel2note = np.pad(mel2note, (0, max(0, n_frames - len(mel2note))))[:n_frames]
    slur = [int(x) for x in param.get('note_slur', '0').split()]
    # note onsets = start frame of each note whose slur flag is 0
    onsets = []
    pos = 0
    for i, dur in enumerate(note_frames):
        if i >= len(slur) or slur[i] == 0:
            onsets.append(min(pos, n_frames - 1))
        pos += int(dur)
    # rest / silence frames from phoneme grid
    ph_dur = caveat_durations(param['ph_dur'].split())
    ph_frames = dur_sec_to_frames(np.array(ph_dur, np.float32), timestep)
    mel2ph = LengthRegulator()(torch.LongTensor(ph_frames)[None])[0].numpy()
    mel2ph = np.pad(mel2ph, (0, max(0, n_frames - len(mel2ph))))[:n_frames]
    ph_seq = param['ph_seq'].split()
    rest_mask = np.zeros(n_frames, dtype=bool)
    for i, ph in enumerate(ph_seq):
        if ph in REST_PHONEMES:
            idx = np.where(mel2ph == i + 1)[0]
            rest_mask[idx] = True
    return mel2note.astype(np.int64), np.array(onsets, dtype=np.int64), rest_mask


def caveat_durations(seq):
    return [float(x) for x in seq]


def capture_attention(attn, store, li):
    """Manual attention forward (bound to one Attention module) recording probs."""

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
        p = torch.softmax(scores, dim=-1)[0]  # [H, T, T] (batch = 1)
        store.append((li, p.detach().cpu()))
        out = torch.matmul(p.to(v.dtype), v)
        out = out.transpose(0, 1).reshape(bsz, seq_len, attn.inner_dim)
        return attn.to_out(out)

    return fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', type=pathlib.Path, required=True)
    ap.add_argument('--spk', type=str, default='Yousa_Normal')
    ap.add_argument('--lang', type=str, default='zh')
    ap.add_argument('--exp', type=str, default='1205_dit_acoustic')
    ap.add_argument('--out', type=pathlib.Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from utils.hparams import hparams
    params = json.loads(args.ds.read_text(encoding='utf8'))
    param = dict(params[0])
    param['spk_mix'] = {args.spk: 1.0}
    param['lang'] = args.lang

    infer = build_infer(args.exp)
    batch = infer.preprocess_input(param, idx=0)
    model = infer.model
    backbone = model.diffusion.velocity_fn
    T = batch['mel2ph'].shape[1]
    timestep = hparams['hop_size'] / hparams['audio_sample_rate']
    mel2note, onsets, rest_mask = frame_ids(param, timestep, T)
    mel2ph = batch['mel2ph'][0].cpu().numpy()
    print(f'sample={param.get("name")} frames={T} notes={len(onsets)} onsets '
          f'rest_frames={int(rest_mask.sum())}')

    # capture cond + normalized src/noise (same approach as the attention script)
    rec = {}
    orig_aux = model.aux_decoder.forward
    orig_vel = model.diffusion.velocity_fn.forward
    calls = []

    def aux_wrap(condition, infer=True):
        out = orig_aux(condition, infer=infer)
        rec['aux'] = out.detach()
        return out

    def vel_wrap(spec, step, cond, *a, **k):
        calls.append((spec.detach().clone(), cond.detach().clone()))
        return orig_vel(spec, step, cond, *a, **k)

    model.aux_decoder.forward = aux_wrap
    model.diffusion.velocity_fn.forward = vel_wrap
    try:
        with torch.no_grad():
            infer.forward_model(batch)
    finally:
        model.aux_decoder.forward = orig_aux
        model.diffusion.velocity_fn.forward = orig_vel
    x0, cond = calls[0]
    norm = model.diffusion.norm_spec(rec['aux']).transpose(-2, -1)[:, None, :, :]
    t_start = 0.4
    noise = (x0 - t_start * norm) / (1.0 - t_start)

    # geometry helpers
    idx = np.arange(T)
    onset_mask = np.zeros(T, dtype=bool)
    onset_mask[onsets] = True
    onset_chance = onset_mask.mean()
    d_onset = np.min(np.abs(idx[:, None] - onsets[None, :]), axis=1)  # distance to nearest onset
    base_d_onset = d_onset.mean()
    same_note = (mel2note[:, None] == mel2note[None, :]).astype(np.float32)
    same_ph = (mel2ph[:, None] == mel2ph[None, :]).astype(np.float32)
    rest_chance = rest_mask.mean()

    # ---- content-similarity masks (what does the long-range attention target?) ----
    from utils.infer_utils import resample_align_curve
    f0 = resample_align_curve(
        np.array(param['f0_seq'].split(), np.float32),
        original_timestep=float(param['f0_timestep']),
        target_timestep=timestep, align_length=T)
    semi = np.where(f0 > 0, 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), np.nan)
    valid_pitch = ~np.isnan(semi)
    dp = np.abs(semi[:, None] - semi[None, :])
    same_pitch = (dp < 0.5).astype(np.float32)
    same_pitch_chance = float(np.nanmean(np.where(valid_pitch[:, None] & valid_pitch[None, :],
                                                 dp < 0.5, np.nan)))

    # phoneme identity (token -> dictionary id), repeated vowels/phonemes
    tokens = batch['tokens'][0].cpu().numpy()
    ph_ids = np.zeros(T, dtype=np.int64)
    nz = mel2ph > 0
    ph_ids[nz] = tokens[np.clip(mel2ph[nz] - 1, 0, len(tokens) - 1)]
    same_ph_id = (ph_ids[:, None] == ph_ids[None, :]).astype(np.float32)
    same_ph_id_chance = float(same_ph_id.mean())

    # phrase id: consecutive non-rest segments
    phrase = np.full(T, -1, dtype=np.int64)
    cur = 0
    for i in range(T):
        if rest_mask[i]:
            phrase[i] = -1
        else:
            phrase[i] = cur
        if rest_mask[i] and (i + 1 >= T or not rest_mask[i + 1]):
            cur += 1
    same_phrase = ((phrase[:, None] == phrase[None, :]) & (phrase[:, None] >= 0)).astype(np.float32)
    same_phrase_chance = float(same_phrase.mean())
    print(f'chance: same_note={same_note.mean():.3f} same_ph_id={same_ph_id_chance:.3f} '
          f'same_pitch={same_pitch_chance:.3f} same_phrase={same_phrase_chance:.3f} rest={rest_chance:.3f}')

    results = {}
    for t in T_VALUES:
        x_t = t * norm + (1.0 - t) * noise
        step = torch.tensor([t * model.diffusion.time_scale_factor], device=norm.device)
        store = []
        originals = {}
        for li, block in enumerate(backbone.transformer_blocks):
            originals[li] = block.attn.forward
            block.attn.forward = capture_attention(block.attn, store, li)
        with torch.no_grad():
            _ = backbone(x_t, step, cond)
        for li, block in enumerate(backbone.transformer_blocks):
            block.attn.forward = originals[li]

        layer_stats = {}
        for li, p in store:
            p = p.numpy()  # [H,T,T]
            onset_mass = p[:, :, onset_mask].sum(-1).mean()                     # [T] -> scalar
            rest_mass = p[:, :, rest_mask].sum(-1).mean()
            same_note_mass = (p * same_note[None]).sum(-1).mean()
            same_ph_mass = (p * same_ph[None]).sum(-1).mean()
            same_ph_id_mass = (p * same_ph_id[None]).sum(-1).mean()
            same_pitch_mass = (p * same_pitch[None]).sum(-1).mean()
            same_phrase_mass = (p * same_phrase[None]).sum(-1).mean()
            d_att = (p * d_onset[None, None, :]).sum(-1).mean()
            layer_stats[li] = dict(
                onset_mass=float(onset_mass),
                onset_enrich=float(onset_mass / max(onset_chance, 1e-9)),
                rest_mass=float(rest_mass),
                rest_enrich=float(rest_mass / max(rest_chance, 1e-9)),
                same_note=float(same_note_mass),
                same_ph=float(same_ph_mass),
                same_ph_id_enrich=float(same_ph_id_mass / max(same_ph_id_chance, 1e-9)),
                same_pitch_enrich=float(same_pitch_mass / max(same_pitch_chance, 1e-9)),
                same_phrase_enrich=float(same_phrase_mass / max(same_phrase_chance, 1e-9)),
                onset_dist=float(d_att),
                onset_dist_ratio=float(d_att / max(base_d_onset, 1e-9)),
            )
        results[t] = layer_stats
        print(f't={t:.2f}: onset_enrich=' + ' '.join(
            f'{layer_stats[li]["onset_enrich"]:.2f}' for li in range(len(backbone.transformer_blocks))))
        if t in (0.4, 0.7):
            for li in (0, 3, 7):
                p = None
                for l2, pp in store:
                    if l2 == li:
                        p = pp.mean(0).numpy()
                np.save(args.out / f'attn_map_L{li}_t{t:.2f}.npy', p)
            # attention map with onset lines
            p = None
            for l2, pp in store:
                if l2 == 7:
                    p = pp.mean(0).numpy()
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(p, aspect='auto', origin='lower', cmap='magma')
            for on in onsets:
                ax.axhline(on, color='cyan', lw=0.4, alpha=0.5)
                ax.axvline(on, color='cyan', lw=0.4, alpha=0.5)
            ax.set_title(f'L7 head-avg attention + note onsets (cyan), t={t:.2f}')
            ax.set_xlabel('key frame')
            ax.set_ylabel('query frame')
            plt.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(args.out / f'attn_onsets_L7_t{t:.2f}.png', dpi=120)
            plt.close(fig)

    # plots
    layers = range(len(backbone.transformer_blocks))
    fig, axes = plt.subplots(1, 5, figsize=(24, 4))
    for name, ax in zip(('onset_enrich', 'rest_enrich', 'same_pitch_enrich',
                         'same_ph_id_enrich', 'same_phrase_enrich'), axes):
        for t in T_VALUES:
            ax.plot(list(layers), [results[t][li][name] for li in layers], marker='o', label=f't={t:.2f}')
        ax.axhline(1.0, color='gray', ls='--', lw=0.8)
        ax.set_xlabel('layer')
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / 'boundary_alignment.png', dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(layers))
    w = 0.35
    for i, t in enumerate((0.4, 0.98)):
        ax.bar(x + (i - 0.5) * w, [results[t][li]['same_note'] for li in layers], w,
               label=f'same-note t={t:.2f}')
        ax.plot(x + (i - 0.5) * w, [results[t][li]['same_ph'] for li in layers], 'k--', marker='.', label=f'same-ph t={t:.2f}')
    ax.set_xlabel('layer')
    ax.set_ylabel('attention mass')
    ax.set_title('Same-note / same-phoneme attention mass')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.3, axis='y')
    fig.tight_layout()
    fig.savefig(args.out / 'same_note_phoneme.png', dpi=130)
    plt.close(fig)

    with open(args.out / 'boundary_stats.json', 'w', encoding='utf8') as f:
        json.dump({str(t): {str(k): v for k, v in d.items()} for t, d in results.items()}, f, indent=2)
    print('saved', args.out)


if __name__ == '__main__':
    main()
