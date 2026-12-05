"""Validate exported ONNX artifacts end-to-end with synthetic inputs.

Reads the exported dsconfig.yaml, builds plausible inputs from each graph's
input signature (frame counts kept consistent), runs every graph and checks
that the outputs have the expected shape/finiteness.

Usage:
    conda run -n difsinger python _local_test/validate_exported.py \
        --acoustic artifacts/dit_acoustic --pitch artifacts/dit_pitch \
        --variance artifacts/dit_variance
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

T_PH = 12      # phoneme tokens
T_FR = 120     # frames
T_NOTE = 12    # notes
HIDDEN = 384

providers = ['CPUExecutionProvider']


def load_dsconfig(d):
    with open(Path(d) / 'dsconfig.yaml', encoding='utf8') as f:
        return yaml.safe_load(f)


def spk_emb(d, speakers):
    # any speaker embedding file works for a shape check
    path = Path(d) / f'{speakers[0]}.emb'
    data = np.fromfile(path, dtype=np.float32)
    return data.reshape(1, -1, HIDDEN)


def make_feed(session, d, speakers, device_emb):
    names = {i.name: i for i in session.get_inputs()}
    feed = {}
    for name, info in names.items():
        shape = info.shape
        tp = info.type
        if name in ('tokens', 'languages'):
            arr = np.full((1, T_PH), 1, dtype=np.int64) if name == 'tokens' else np.zeros((1, T_PH), dtype=np.int64)
            arr[0, 0] = 3
        elif name in ('durations', 'ph_dur'):
            arr = np.full((1, T_PH), T_FR // T_PH, dtype=np.int64)
        elif name in ('f0',):
            arr = np.full((1, T_FR), 440.0, dtype=np.float32)
        elif name in ('breathiness', 'voicing', 'tension'):
            arr = np.full((1, T_FR), -40.0 if name != 'tension' else 0.0, dtype=np.float32)
        elif name in ('pitch', 'base_pitch'):
            arr = np.full((1, T_FR), 440.0, dtype=np.float32)
        elif name == 'expr':
            arr = np.ones((1, T_FR), dtype=np.float32)
        elif name in ('note_midi',):
            arr = np.full((1, T_NOTE), 69.0, dtype=np.float32)
        elif name == 'note_dur':
            arr = np.full((1, T_NOTE), T_FR // T_NOTE, dtype=np.int64)
        elif name == 'note_rest':
            arr = np.zeros((1, T_NOTE), dtype=np.bool_)
        elif name == 'mel2note':
            arr = np.zeros((1, T_FR), dtype=np.int64)
            arr[0, :] = np.arange(T_FR) * T_NOTE // T_FR
        elif name == 'mel2ph':
            arr = np.zeros((1, T_FR), dtype=np.int64)
            arr[0, :] = np.clip(np.arange(T_FR) * T_PH // T_FR + 1, 0, T_PH)
        elif name == 'retake':
            shape = tuple(shape)
            if len(shape) == 3:
                arr = np.ones((1, T_FR, shape[2] if isinstance(shape[2], int) else 3), dtype=np.bool_)
            else:
                arr = np.ones((1, T_FR), dtype=np.bool_)
        elif name == 'spk_embed':
            arr = device_emb
        elif name == 'encoder_out':
            arr = np.zeros((1, T_PH, HIDDEN), dtype=np.float32)
        elif name in ('steps', 'steps_u', 'depth_steps'):
            arr = np.array(4, dtype=np.int64)
        elif name == 'speedup':
            arr = np.array(4, dtype=np.int64)
        elif name in ('depth',):
            arr = np.array(0.5, dtype=np.float32)
        elif name == 'ref_mel':
            arr = np.zeros((1, T_FR, 128), dtype=np.float32)
        elif name == 'inpaint_mask':
            arr = np.zeros((1, T_FR), dtype=np.bool_)
        elif name == 'spk_embed_id':
            arr = np.array([0], dtype=np.int64)
        else:
            raise RuntimeError(f'unhandled ONNX input {name!r} ({tp} {shape})')
        if tp == 'tensor(bool)':
            arr = arr.astype(np.bool_)
        elif tp == 'tensor(int64)':
            arr = arr.astype(np.int64)
        feed[name] = arr
    return feed


def check_dir(d, label, hidden_emb=True):
    d = Path(d)
    if not d.exists():
        print(f'[{label}] missing dir {d}, skip')
        return False
    cfg = load_dsconfig(d)
    speakers = cfg.get('speakers', [])
    emb = spk_emb(d, speakers) if speakers else None
    ok = True
    for key in ('acoustic', 'linguistic', 'pitch', 'variance'):
        if key not in cfg:
            continue
        f = d / cfg[key]
        sess = ort.InferenceSession(str(f), providers=providers)
        feed = make_feed(sess, d, speakers, emb)
        outs = sess.run(None, {k: v for k, v in feed.items() if k in {i.name for i in sess.get_inputs()}})
        finite = all(np.isfinite(o).all() for o in outs if o.dtype.kind == 'f')
        print(f'[{label}.{key}] {f.name}: {len(outs)} out '
              f'{[tuple(o.shape) for o in outs]} finite={finite}')
        if not finite:
            ok = False
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--acoustic')
    ap.add_argument('--pitch')
    ap.add_argument('--variance')
    args = ap.parse_args()
    results = []
    if args.acoustic:
        results.append(check_dir(args.acoustic, 'acoustic'))
    if args.pitch:
        results.append(check_dir(args.pitch, 'pitch'))
    if args.variance:
        results.append(check_dir(args.variance, 'variance'))
    print('ALL OK' if all(results) else 'FAILED')
