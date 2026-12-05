"""Real-data, CPU-only forward smoke test for the variance and acoustic configs.

Catches dataset/config mismatches (like the earlier missing `note_midi` attr)
before the long GPU trainings start.
"""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch


def smoke_variance():
    from utils.hparams import set_hparams, hparams
    set_hparams(config='configs/dit_variance.yaml', exp_name='dit_variance', print_hparams=False)
    from training.variance_task import VarianceDataset
    from modules.toplevel import DiffSingerVariance
    from utils.phoneme_utils import load_phoneme_dictionary

    ds = VarianceDataset('train')
    batch = ds.collater([ds[0], ds[1]])
    print('variance batch:', {k: tuple(v.shape) for k, v in batch.items() if hasattr(v, 'shape')})
    model = DiffSingerVariance(vocab_size=len(load_phoneme_dictionary())).eval()
    with torch.no_grad():
        out = model(
            batch['tokens'], languages=batch['languages'],
            midi=batch.get('midi'), ph2word=batch.get('ph2word'),
            ph_dur=batch['ph_dur'], mel2ph=batch['mel2ph'],
            note_midi=batch.get('note_midi'), note_rest=batch.get('note_rest'),
            note_dur=batch.get('note_dur'), note_glide=batch.get('note_glide'),
            mel2note=batch.get('mel2note'),
            base_pitch=batch.get('base_pitch'), pitch=batch.get('pitch'),
            energy=batch.get('energy'), breathiness=batch.get('breathiness'),
            voicing=batch.get('voicing'), tension=batch.get('tension'),
            spk_id=batch['spk_ids'], infer=False
        )
    dur_pred, pitch_pred, var_pred = out
    shapes = []
    for part in (pitch_pred, var_pred):
        if part is None:
            shapes.append(None)
        elif isinstance(part, dict):
            shapes.append({k: tuple(v.shape) for k, v in part.items()})
        else:
            shapes.append(tuple(part[0].shape))
    print('variance train forward OK:', shapes)
    # inference path (diffusion sampling)
    model.eval()
    with torch.no_grad():
        out = model(
            batch['tokens'], midi=None, ph2word=None, languages=batch['languages'],
            ph_dur=batch['ph_dur'], mel2ph=batch['mel2ph'],
            note_midi=batch.get('note_midi'), note_rest=batch.get('note_rest'),
            note_dur=batch.get('note_dur'), mel2note=batch.get('mel2note'),
            base_pitch=batch.get('base_pitch'), pitch=batch.get('pitch'),
            spk_id=batch['spk_ids'], infer=True
        )
    print('variance infer OK:', [None if o is None else (sorted(o.keys()) if isinstance(o, dict) else tuple(o.shape))
                                 for o in out])


def smoke_acoustic():
    from utils.hparams import set_hparams, hparams
    set_hparams(config='configs/dit_acoustic.yaml', exp_name='dit_acoustic', print_hparams=False)
    from training.acoustic_task import AcousticDataset
    from modules.toplevel import DiffSingerAcoustic
    from utils.phoneme_utils import load_phoneme_dictionary

    ds = AcousticDataset('train')
    batch = ds.collater([ds[0], ds[1]])
    print('acoustic batch:', {k: tuple(v.shape) for k, v in batch.items() if hasattr(v, 'shape')})
    model = DiffSingerAcoustic(
        vocab_size=len(load_phoneme_dictionary()), out_dims=hparams['audio_num_mel_bins']
    ).eval()
    variances = {k: batch[k] for k in ('breathiness', 'voicing', 'tension') if k in batch}
    with torch.no_grad():
        out = model(
            batch['tokens'], batch['mel2ph'], batch['f0'], **variances,
            spk_embed_id=batch['spk_ids'], languages=batch['languages'],
            gt_mel=batch['mel'], infer=False
        )
    v_pred, v_gt, t = out.diff_out
    print('acoustic train forward OK:', tuple(v_pred.shape), tuple(v_gt.shape), tuple(t.shape))
    with torch.no_grad():
        out = model(
            batch['tokens'], batch['mel2ph'], batch['f0'], **variances,
            spk_embed_id=batch['spk_ids'], languages=batch['languages'], infer=True
        )
    print('acoustic infer OK:', tuple(out.diff_out.shape))


if __name__ == '__main__':
    for fn in (smoke_variance, smoke_acoustic):
        print('=' * 60)
        print(fn.__name__)
        try:
            fn()
        except Exception:
            traceback.print_exc()
