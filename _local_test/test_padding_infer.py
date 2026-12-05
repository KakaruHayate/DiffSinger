"""Integration test: tail padding at inference must not change valid-frame output.

Simulates the only inference situation in which padding can appear in this repo
(predict_dur "from file" path padding mel2ph with 0): we zero the last frames of
mel2ph and check that the sampled output for the valid frames is unchanged.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

PAD_FRAMES = 8


def run_acoustic():
    from utils.hparams import set_hparams, hparams
    set_hparams(config='configs/dit_acoustic.yaml', exp_name='dit_acoustic', print_hparams=False)
    from training.acoustic_task import AcousticDataset
    from modules.toplevel import DiffSingerAcoustic
    from utils.phoneme_utils import load_phoneme_dictionary

    ds = AcousticDataset('train')
    batch = ds.collater([ds[0], ds[1]])
    model = DiffSingerAcoustic(
        vocab_size=len(load_phoneme_dictionary()), out_dims=hparams['audio_num_mel_bins']
    ).eval()
    variances = {k: batch[k] for k in ('breathiness', 'voicing', 'tension')}

    def infer(mel2ph):
        torch.manual_seed(0)
        with torch.no_grad():
            return model(batch['tokens'], mel2ph, batch['f0'], **variances,
                         spk_embed_id=batch['spk_ids'], languages=batch['languages'],
                         infer=True).diff_out

    out_ref = infer(batch['mel2ph'])
    mel2ph_pad = batch['mel2ph'].clone()
    mel2ph_pad[:, -PAD_FRAMES:] = 0
    out_pad = infer(mel2ph_pad)

    n = batch['mel2ph'].shape[1] - PAD_FRAMES
    diff = (out_ref[:, :n] - out_pad[:, :n]).abs().max().item()
    tail = out_pad[:, n:].abs().max().item()
    print(f'acoustic: valid-frame diff={diff:.3e} (expect 0), padded tail max={tail:.3e} (expect 0)')
    return diff < 1e-5 and tail < 1e-6


def run_variance():
    from utils.hparams import set_hparams, hparams
    set_hparams(config='configs/dit_variance.yaml', exp_name='dit_variance', print_hparams=False)
    from training.variance_task import VarianceDataset
    from modules.toplevel import DiffSingerVariance
    from utils.phoneme_utils import load_phoneme_dictionary

    ds = VarianceDataset('train')
    batch = ds.collater([ds[0], ds[1]])
    model = DiffSingerVariance(vocab_size=len(load_phoneme_dictionary())).eval()

    def infer(mel2ph):
        torch.manual_seed(0)
        with torch.no_grad():
            out = model(
                batch['tokens'], languages=batch['languages'], midi=None, ph2word=None,
                ph_dur=batch['ph_dur'], mel2ph=mel2ph,
                pitch=batch['pitch'], base_pitch=batch['pitch'],
                breathiness=batch['breathiness'], voicing=batch['voicing'],
                tension=batch['tension'], spk_id=batch['spk_ids'], infer=True,
            )
        return out[2]  # dict of variance curves

    out_ref = infer(batch['mel2ph'])
    mel2ph_pad = batch['mel2ph'].clone()
    mel2ph_pad[:, -PAD_FRAMES:] = 0
    out_pad = infer(mel2ph_pad)
    ok = True
    for name in out_ref:
        n = batch['mel2ph'].shape[1] - PAD_FRAMES
        diff = (out_ref[name][:, :n] - out_pad[name][:, :n]).abs().max().item()
        print(f'variance[{name}]: valid-frame diff={diff:.3e}')
        ok = ok and diff < 1e-5
    return ok


if __name__ == '__main__':
    results = [run_acoustic(), run_variance()]
    print('PASS' if all(results) else 'FAIL')
    sys.exit(0 if all(results) else 1)
