"""Create dummy checkpoints + exporter side artifacts for ONNX export smoke tests.

The real artifacts are produced by scripts/binarize.py; this lets us validate the
ONNX exporter before the (long) binarization finishes.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from utils.hparams import set_hparams, hparams

# Dummy experiment names: keep the real checkpoints/<exp> dirs clean for training.
EXPS = [
    ('_onnx_dummy_acoustic', 'configs/dit_acoustic.yaml', 'acoustic'),
    ('_onnx_dummy_pitch', 'configs/dit_pitch.yaml', 'variance'),
    ('_onnx_dummy_variance', 'configs/dit_variance.yaml', 'variance'),
]

for exp_name, config, kind in EXPS:
    print('=' * 60)
    print(exp_name)
    set_hparams(config=config, exp_name=exp_name, print_hparams=False)
    work_dir = ROOT / hparams['work_dir']
    work_dir.mkdir(parents=True, exist_ok=True)

    # dictionaries (exporter copies these from the work dir)
    for lang in ('en', 'ja', 'ko', 'zh'):
        shutil.copy(ROOT / 'dictionaries' / f'dictionary-{lang}.txt', work_dir)

    # speaker map
    spk_map = {}
    for dataset in hparams['datasets']:
        spk_map[dataset['speaker']] = dataset['spk_id']
    with open(work_dir / 'spk_map.json', 'w', encoding='utf8') as f:
        json.dump(spk_map, f, ensure_ascii=False, indent=2)
    # language map (binarizer convention: 1-based, index 0 is padding)
    lang_map = {lang: i + 1 for i, lang in enumerate(('en', 'ja', 'ko', 'zh'))}
    with open(work_dir / 'lang_map.json', 'w', encoding='utf8') as f:
        json.dump(lang_map, f, ensure_ascii=False, indent=2)

    # dummy checkpoint with the correct state dict
    from utils.phoneme_utils import load_phoneme_dictionary
    vocab_size = len(load_phoneme_dictionary())
    if kind == 'acoustic':
        from modules.toplevel import DiffSingerAcoustic
        model = DiffSingerAcoustic(vocab_size=vocab_size, out_dims=hparams['audio_num_mel_bins'])
    else:
        from modules.toplevel import DiffSingerVariance
        model = DiffSingerVariance(vocab_size=vocab_size)
    category = model.category
    ckpt = {
        'category': category,
        'state_dict': {f'model.{k}': v for k, v in model.state_dict().items()},
    }
    ckpt_path = work_dir / 'model_ckpt_steps_1.ckpt'
    torch.save(ckpt, ckpt_path)
    print(f'| saved {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB), params: '
          f'{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')
    del model
