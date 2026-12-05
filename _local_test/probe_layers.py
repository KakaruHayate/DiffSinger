"""Layer-wise linear probing of the DiT acoustic model.

For each DiT block (and each flow timestep t) we train a ridge probe from the
block's hidden features [T, C] to per-frame targets:
  - delta pitch (semitones above the notated pitch)
  - voicing / breathiness / tension (the variance curves)
  - phoneme identity (classification)
  - speaker identity (classification)
Evaluation is leave-one-speaker-out, so numbers measure cross-speaker decodability.

Usage:
    python _local_test/probe_layers.py --exp 1205_dit_acoustic --out _artifacts/analysis/probing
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
MAX_FRAMES = 420

SPEAKERS = [
    ('Yousa_Normal', 'zh', r'J:\ds_dataset\ZH_0722_yousa_norm\yousa_0\transcriptions.csv'),
    ('Yousa_Whisper', 'zh', r'J:\ds_dataset\ZH_0722_yousa_norm\yousa_1\transcriptions.csv'),
    ('Xiayezi', 'zh', r'J:\ds_dataset\ZH_xiayezi_norm\zh\transcriptions.csv'),
    ('Liliko_Default', 'zh', r'J:\ds_dataset\ZH_hanser_dataset_fix_norm\transcriptions.csv'),
    ('Yousa_Classic', 'zh', r'J:\ds_dataset\ZH_0722_yousa_norm\yousa_classic\transcriptions.csv'),
]
N_PER_SPEAKER = 3
DUR_RANGE = (3.5, 6.0)


def build_ds(spk, lang, csv_path, out_dir):
    import csv as _csv
    rows = list(_csv.DictReader(open(csv_path, encoding='utf-8')))
    picked = []
    for r in rows:
        try:
            dur = sum(float(x) for x in r['ph_dur'].split())
        except Exception:
            continue
        if DUR_RANGE[0] <= dur <= DUR_RANGE[1] and len(r['ph_seq'].split()) >= 8:
            picked.append(dict(
                name=r['name'], offset=0.0, ph_seq=r['ph_seq'], ph_dur=r['ph_dur'],
                ph_num=r['ph_num'], note_seq=r['note_seq'], note_dur=r['note_dur'],
                note_slur=r['note_slur'],
            ))
        if len(picked) >= N_PER_SPEAKER:
            break
    path = out_dir / f'{spk}.ds'
    path.write_text(json.dumps(picked, ensure_ascii=False), encoding='utf-8')
    return path


def set_exp(exp, infer=True):
    from utils.hparams import set_hparams
    argv = [sys.argv[0], '--exp_name', exp]
    if infer:
        argv.append('--infer')
    sys.argv = argv
    set_hparams(print_hparams=False)


def run_variance_inference(ds_paths, out_root):
    set_exp('1115_variance')
    from inference.ds_variance import DiffSingerVarianceInfer
    infer = DiffSingerVarianceInfer(ckpt_steps=None, predictions=set())
    out_ds = {}
    for spk, lang, ds_path in ds_paths:
        params = json.loads(ds_path.read_text(encoding='utf8'))
        for p in params:
            p['ph_spk_mix'] = p['spk_mix'] = {spk: 1.0}
            p['lang'] = lang
        out_dir = out_root / 'var' / spk
        infer.run_inference(params, out_dir=out_dir, title=spk)
        out_ds[spk] = json.loads((out_dir / f'{spk}.ds').read_text(encoding='utf8'))
        print(f'[var] {spk}: {len(out_ds[spk])} segments')
    del infer
    torch.cuda.empty_cache()
    return out_ds


def targets_from_param(param, tokens, mel2ph, timestep):
    from utils.infer_utils import resample_align_curve
    T = len(mel2ph)
    f0 = resample_align_curve(
        np.array(param['f0_seq'].split(), np.float32),
        original_timestep=float(param['f0_timestep']),
        target_timestep=timestep, align_length=T)
    voicing = resample_align_curve(np.array(param['voicing'].split(), np.float32),
                                   float(param['voicing_timestep']), timestep, T)
    breath = resample_align_curve(np.array(param['breathiness'].split(), np.float32),
                                  float(param['breathiness_timestep']), timestep, T)
    tension = resample_align_curve(np.array(param['tension'].split(), np.float32),
                                   float(param['tension_timestep']), timestep, T)

    # notated pitch per frame -> delta in semitones
    import librosa
    from modules.fastspeech.tts_modules import LengthRegulator
    from utils.binarizer_utils import dur_sec_to_frames
    note_dur = dur_sec_to_frames(np.array([float(x) for x in param['note_dur'].split()], np.float32), timestep)
    mel2note = LengthRegulator()(torch.LongTensor(note_dur)[None])[0].numpy()
    mel2note = np.pad(mel2note, (0, max(0, T - len(mel2note))))[:T]
    import re as _re
    note_midi = np.full(len(param['note_seq'].split()), np.nan, dtype=np.float32)
    for i, n in enumerate(param['note_seq'].split()):
        if n == 'rest':
            continue
        m = _re.match(r'^([A-Ga-g][#b]?-?\d+)', n)   # strip cent offsets like 'F#4-3'
        if m:
            note_midi[i] = librosa.note_to_midi(m.group(1), round_midi=False)
    base_midi = np.full(T, np.nan, dtype=np.float32)
    valid_note = (mel2note > 0) & (mel2note <= len(note_midi))
    base_midi[valid_note] = note_midi[mel2note[valid_note] - 1]
    f0_semi = 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0)
    delta = f0_semi - 12.0 * np.log2(np.maximum(
        440.0 * 2 ** ((base_midi - 69.0) / 12.0), 1e-6) / 440.0)
    valid_delta = np.isfinite(delta) & (f0 > 0) & (np.abs(delta) <= 12.0)
    delta = np.where(valid_delta, np.clip(delta, -12.0, 12.0), 0.0).astype(np.float32)

    ph_ids = np.zeros(T, dtype=np.int64)
    nz = mel2ph > 0
    ph_ids[nz] = tokens[np.clip(mel2ph[nz] - 1, 0, len(tokens) - 1)]
    f0_sem = 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0)
    return dict(delta=delta, delta_valid=valid_delta.astype(np.float32),
                f0_sem=f0_sem.astype(np.float32),
                voicing=voicing.astype(np.float32),
                breathiness=breath.astype(np.float32),
                tension=tension.astype(np.float32),
                ph_ids=ph_ids, f0=f0.astype(np.float32), f0_valid=(f0 > 0).astype(np.float32))


def capture_common(infer, param, device='cuda'):
    model = infer.model
    batch = infer.preprocess_input(param, idx=0)
    rec = {}
    calls = []
    orig_aux = model.aux_decoder.forward
    orig_vel = model.diffusion.velocity_fn.forward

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
    t_start = float(calls[0][0].reshape(-1)[0]) / model.diffusion.time_scale_factor
    noise = (x0 - t_start * norm) / (1.0 - t_start)
    return batch, norm, noise, cond


def collect_dit_features(infer, samples, timestep):
    model = infer.model
    backbone = model.diffusion.velocity_fn
    n_layers = len(backbone.transformer_blocks)
    feats = {t: {li: [] for li in range(n_layers)} for t in T_VALUES}
    labels = []
    for si, (spk_idx, spk, param) in enumerate(samples):
        batch, norm, noise, cond = capture_common(infer, param)
        T = norm.shape[-1]
        stride = max(1, int(np.ceil(T / MAX_FRAMES)))
        keep = np.arange(0, T, stride)
        tg = targets_from_param(param, batch['tokens'][0].cpu().numpy(),
                                batch['mel2ph'][0].cpu().numpy(), timestep)
        labels.append(dict(spk=spk_idx, **{k: v[keep] for k, v in tg.items()}))
        for t in T_VALUES:
            x_t = t * norm + (1.0 - t) * noise
            step = torch.tensor([t * model.diffusion.time_scale_factor], device=norm.device)
            store = {}

            def mk_hook(li):
                def hook(module, inp, out):
                    store[li] = out.detach()[0].float().cpu().numpy()[keep]
                return hook

            hooks = [blk.register_forward_hook(mk_hook(li))
                     for li, blk in enumerate(backbone.transformer_blocks)]
            with torch.no_grad():
                _ = backbone(x_t, step, cond)
            for h in hooks:
                h.remove()
            for li in range(n_layers):
                feats[t][li].append(store[li])
        print(f'  sample {si + 1}/{len(samples)}: {spk} T={T} keep={len(keep)}')
    return feats, labels


def _add_bias(X):
    return np.concatenate([X, np.ones((X.shape[0], 1), dtype=X.dtype)], axis=1)


def ridge_r2(Xtr, ytr, Xte, yte, alpha=1.0):
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr = _add_bias((Xtr - mu) / sd)
    Xte = _add_bias((Xte - mu) / sd)
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1], dtype=Xtr.dtype)
    A[-1, -1] -= alpha  # do not regularize the bias
    w = np.linalg.solve(A, Xtr.T @ ytr)
    pred = Xte @ w
    ss_res = ((yte - pred) ** 2).sum()
    ss_tot = ((yte - yte.mean()) ** 2).sum()
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def ridge_classify(Xtr, ytr, Xte, yte, n_classes, alpha=1.0):
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr = _add_bias((Xtr - mu) / sd)
    Xte = _add_bias((Xte - mu) / sd)
    Y = np.zeros((len(ytr), n_classes), dtype=np.float32)
    Y[np.arange(len(ytr)), ytr] = 1.0
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1], dtype=Xtr.dtype)
    A[-1, -1] -= alpha
    W = np.linalg.solve(A, Xtr.T @ Y)
    pred = (Xte @ W).argmax(1)
    return float((pred == yte).mean())


def probe(feats, labels, n_layers):
    n_spk = max(l['spk'] for l in labels) + 1
    n_ph = int(max(l['ph_ids'].max() for l in labels)) + 1
    results = {t: {} for t in T_VALUES}
    for t in T_VALUES:
        X = {li: np.concatenate(feats[t][li], axis=0) for li in range(n_layers)}
        y_delta = np.concatenate([l['delta'] for l in labels])
        v_delta = np.concatenate([l['delta_valid'] for l in labels])
        y_f0sem = np.concatenate([l['f0_sem'] for l in labels])
        v_f0sem = np.concatenate([l['f0_valid'] for l in labels])
        y_voi = np.concatenate([l['voicing'] for l in labels])
        y_bre = np.concatenate([l['breathiness'] for l in labels])
        y_ten = np.concatenate([l['tension'] for l in labels])
        ph = np.concatenate([l['ph_ids'] for l in labels])
        spk = np.concatenate([np.full(len(l['ph_ids']), l['spk']) for l in labels])
        utt = np.concatenate([np.full(len(l['ph_ids']), i) for i, l in enumerate(labels)])
        utts = np.unique(utt)
        utt_fold = {u: i % 5 for i, u in enumerate(np.random.RandomState(0).permutation(utts))}
        utt_fold_arr = np.array([utt_fold[u] for u in utt])
        # contiguous-block CV inside the same speaker: "is the information present?"
        n = len(y_delta)
        block_fold = (np.arange(n) // 120) % 5
        for li in range(n_layers):
            r2 = {k: [] for k in ('f0sem', 'voicing', 'breathiness', 'tension')}
            r2w = {k: [] for k in ('f0sem', 'voicing', 'breathiness', 'tension')}
            acc_ph, acc_spk = [], []
            acc_ph_within = []
            for k_fold in range(5):
                trw = block_fold != k_fold
                tew = ~trw
                r2w['f0sem'].append(ridge_r2(X[li][trw][v_f0sem[trw] > 0], y_f0sem[trw][v_f0sem[trw] > 0],
                                             X[li][tew][v_f0sem[tew] > 0], y_f0sem[tew][v_f0sem[tew] > 0]))
                for k, y in (('voicing', y_voi), ('breathiness', y_bre), ('tension', y_ten)):
                    r2w[k].append(ridge_r2(X[li][trw], y[trw], X[li][tew], y[tew]))
                acc_ph_within.append(ridge_classify(X[li][trw], ph[trw], X[li][tew], ph[tew], n_ph))
            for held in range(n_spk):
                tr = spk != held
                te = ~tr
                r2['f0sem'].append(ridge_r2(X[li][tr][v_f0sem[tr] > 0], y_f0sem[tr][v_f0sem[tr] > 0],
                                            X[li][te][v_f0sem[te] > 0], y_f0sem[te][v_f0sem[te] > 0]))
                for k, y in (('voicing', y_voi), ('breathiness', y_bre), ('tension', y_ten)):
                    r2[k].append(ridge_r2(X[li][tr], y[tr], X[li][te], y[te]))
                acc_ph.append(ridge_classify(X[li][tr], ph[tr], X[li][te], ph[te], n_ph))
                tr_u = utt_fold_arr != held % 5
                acc_spk.append(ridge_classify(X[li][tr_u], spk[tr_u], X[li][~tr_u], spk[~tr_u], n_spk))
            results[t][li] = {
                **{f'r2_{k}': float(np.mean(v) if v else np.nan) for k, v in r2.items()},
                **{f'r2w_{k}': float(np.mean(v) if v else np.nan) for k, v in r2w.items()},
                'acc_phoneme': float(np.mean(acc_ph)),
                'acc_phoneme_within': float(np.mean(acc_ph_within)),
                'acc_speaker': float(np.mean(acc_spk)),
            }
        print(f't={t:.2f}: R2 f0sem=' + ' '.join(f'{results[t][li]["r2_f0sem"]:.2f}' for li in range(n_layers)))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=str, default='1205_dit_acoustic')
    ap.add_argument('--out', type=pathlib.Path, default=ROOT / '_artifacts' / 'analysis' / 'probing')
    ap.add_argument('--reuse', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    work = args.out / 'work'
    (work / 'ds').mkdir(parents=True, exist_ok=True)

    # 1) build .ds files
    ds_paths = []
    for spk, lang, csv_path in SPEAKERS:
        p = build_ds(spk, lang, csv_path, work / 'ds')
        ds_paths.append((spk, lang, p))
        print(f'[ds] {spk}: {p}')

    # 2) variance inference to get curves/pitch
    var_params = run_variance_inference(ds_paths, work)

    # 3) acoustic features
    set_exp(args.exp)
    from inference.ds_acoustic import DiffSingerAcousticInfer
    from utils.hparams import hparams
    timestep = hparams['hop_size'] / hparams['audio_sample_rate']
    infer = DiffSingerAcousticInfer(load_vocoder=False)
    samples = []
    for spk_idx, (spk, lang, _) in enumerate(ds_paths):
        for param in var_params[spk]:
            p = dict(param)
            p['ph_spk_mix'] = p['spk_mix'] = {spk: 1.0}
            p['lang'] = lang
            samples.append((spk_idx, spk, p))
    cache = args.out / 'features_cache.npz'
    if args.reuse and cache.exists():
        z = np.load(cache, allow_pickle=True)
        feats = {t: {li: [z[f'f_{t:.2f}_{li}_{si}'] for si in range(len(samples))]
                     for li in range(8)} for t in T_VALUES}
        labels = list(z['labels'])
        print(f'loaded cached features: {cache}')
    else:
        print(f'collecting features for {len(samples)} segments...')
        feats, labels = collect_dit_features(infer, samples, timestep)
        np.savez_compressed(cache, labels=np.array(labels, dtype=object),
                            **{f'f_{t:.2f}_{li}_{si}': feats[t][li][si]
                               for t in T_VALUES for li in range(8) for si in range(len(samples))})
    n_layers = len(infer.model.diffusion.velocity_fn.transformer_blocks)

    # 4) probes
    results = probe(feats, labels, n_layers)
    with open(args.out / 'probe_results.json', 'w', encoding='utf8') as f:
        json.dump({str(t): {str(k): v for k, v in d.items()} for t, d in results.items()}, f, indent=2)

    # 5) plots
    layers = np.arange(n_layers)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, key in zip(axes.flat[:4], ('f0sem', 'voicing', 'breathiness', 'tension')):
        for t in T_VALUES:
            ax.plot(layers, [results[t][li]['r2w_' + key] for li in layers], marker='o',
                    label=f'within t={t:.2f}')
            ax.plot(layers, [results[t][li]['r2_' + key] for li in layers], marker='s', ls='--',
                    alpha=0.55, label=f'cross t={t:.2f}')
        ax.set_xlabel('DiT layer')
        ax.set_ylabel('R²')
        ax.set_title(f'probe: {key} (solid=within-speaker, dashed=cross-speaker)')
        ax.grid(alpha=.3)
    axes.flat[0].legend(fontsize=6, ncol=2)
    for ax, key in zip(axes.flat[4:], ('acc_phoneme_within', 'acc_phoneme')):
        for t in T_VALUES:
            ax.plot(layers, [results[t][li][key] for li in layers], marker='o', label=f't={t:.2f}')
        ax.set_xlabel('DiT layer')
        ax.set_ylabel('accuracy')
        ax.set_title(key)
        ax.grid(alpha=.3)
    fig.suptitle(f'Layer-wise linear probes ({args.exp})')
    fig.tight_layout()
    fig.savefig(args.out / 'probe_curves.png', dpi=130)
    plt.close(fig)
    print('saved', args.out)


if __name__ == '__main__':
    main()
