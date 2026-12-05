"""Smoke test: build the three DiT models, check params, forward shapes."""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from utils.hparams import set_hparams, hparams


def vcount(m):
    return sum(p.numel() for p in m.parameters())


def check_acoustic():
    set_hparams(config='configs/dit_acoustic.yaml', exp_name='', print_hparams=False)
    from modules.toplevel import DiffSingerAcoustic
    from utils.phoneme_utils import load_phoneme_dictionary
    vocab = len(load_phoneme_dictionary())
    print('vocab size:', vocab)
    m = DiffSingerAcoustic(vocab_size=vocab, out_dims=hparams['audio_num_mel_bins']).eval()
    print('acoustic total params: %.3f M' % (vcount(m) / 1e6))
    bb = m.diffusion.velocity_fn
    print('acoustic backbone params: %.3f M' % (vcount(bb) / 1e6))

    B, T_ph, T_s = 2, 12, 48
    tokens = torch.randint(1, vocab, (B, T_ph))
    mel2ph = torch.clamp(torch.arange(T_s)[None].repeat(B, 1) * T_ph // T_s + 1, max=T_ph)
    f0 = torch.full((B, T_s), 220.0)
    variances = {name: torch.zeros(B, T_s) for name in ('breathiness', 'voicing', 'tension')}
    gt_mel = torch.randn(B, T_s, hparams['audio_num_mel_bins']) * 2 - 6
    langs = torch.zeros(B, T_ph, dtype=torch.long)
    spk = torch.tensor([0, 1])

    with torch.no_grad():
        out = m(tokens, mel2ph, f0, **variances, spk_embed_id=spk, languages=langs,
                infer=True)
        print('acoustic infer mel:', tuple(out.diff_out.shape))

    m.train()
    out = m(tokens, mel2ph, f0, **variances, spk_embed_id=spk, languages=langs,
            gt_mel=gt_mel, infer=False)
    v_pred, v_gt, t = out.diff_out
    print('acoustic train v_pred:', tuple(v_pred.shape), 't:', tuple(t.shape))


def _make_pitch_batch(B, T_ph, T_s, T_n, device='cpu'):
    return dict(
        txt_tokens=torch.randint(1, 100, (B, T_ph)),
        midi=torch.full((B, T_ph), 60, dtype=torch.long),
        ph2word=torch.arange(1, T_ph + 1)[None].repeat(B, 1),
        ph_dur=torch.full((B, T_ph), T_s // T_ph),
        word_dur=None,
        mel2ph=torch.clamp(torch.arange(T_s)[None].repeat(B, 1) * T_ph // T_s + 1, max=T_ph),
        note_midi=torch.full((B, T_n), 60.0),
        note_rest=torch.zeros(B, T_n, dtype=torch.bool),
        note_dur=torch.full((B, T_n), T_s // T_n),
        note_glide=None,
        mel2note=torch.clamp(torch.arange(T_s)[None].repeat(B, 1) * T_n // T_s, max=T_n - 1),
        base_pitch=torch.full((B, T_s), 261.6),
        pitch=torch.full((B, T_s), 265.0),
        spk_id=torch.tensor([0, 1]),
        languages=torch.zeros(B, T_ph, dtype=torch.long),
    )


def check_pitch():
    set_hparams(config='configs/dit_pitch.yaml', exp_name='', print_hparams=False)
    from modules.toplevel import DiffSingerVariance
    from utils.phoneme_utils import load_phoneme_dictionary
    vocab = len(load_phoneme_dictionary())
    m = DiffSingerVariance(vocab_size=vocab).eval()
    print('pitch-model total params: %.3f M' % (vcount(m) / 1e6))
    print('pitch backbone params: %.3f M' % (vcount(m.pitch_predictor.velocity_fn) / 1e6))

    B, T_ph, T_s, T_n = 2, 12, 48, 8
    batch = _make_pitch_batch(B, T_ph, T_s, T_n)
    with torch.no_grad():
        dur_out, pitch_out, var_out = m(infer=True, **batch)
        print('pitch infer:', tuple(pitch_out.shape))
    m.train()
    dur_out, pitch_out, var_out = m(infer=False, **batch)
    print('pitch train:', tuple(pitch_out[0].shape))


def check_variance():
    set_hparams(config='configs/dit_variance.yaml', exp_name='', print_hparams=False)
    from modules.toplevel import DiffSingerVariance
    from utils.phoneme_utils import load_phoneme_dictionary
    vocab = len(load_phoneme_dictionary())
    m = DiffSingerVariance(vocab_size=vocab).eval()
    print('variance-model total params: %.3f M' % (vcount(m) / 1e6))
    print('variance backbone params: %.3f M' % (vcount(m.variance_predictor.velocity_fn) / 1e6))

    B, T_ph, T_s, T_n = 2, 12, 48, 8
    batch = _make_pitch_batch(B, T_ph, T_s, T_n)
    # variance model predicts curves from the *ground-truth* pitch
    for v in ('breathiness', 'voicing', 'tension'):
        batch[v] = torch.full((B, T_s), 0.5)
    with torch.no_grad():
        dur_out, pitch_out, var_out = m(infer=True, **batch)
        print('variance infer:', [tuple(x.shape) for x in var_out])
    m.train()
    dur_out, pitch_out, var_out = m(infer=False, **batch)
    print('variance train:', [tuple(x[0].shape) for x in var_out])


if __name__ == '__main__':
    for fn in (check_acoustic, check_pitch, check_variance):
        print('=' * 60)
        print(fn.__name__)
        try:
            fn()
        except Exception:
            traceback.print_exc()
