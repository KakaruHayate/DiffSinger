"""Run the exported DiT ONNX models with synthetic inputs (graph validity check)."""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
providers = ['CPUExecutionProvider']


def emb(path, hidden=384):
    data = np.fromfile(path, dtype=np.float32)
    assert data.size % hidden == 0, (path, data.size)
    return data.reshape(1, -1, hidden)


def run_acoustic():
    d = ROOT / 'artifacts' / '_onnx_test' / 'acoustic'
    f = glob.glob(str(d / '*.onnx'))[0]
    s = ort.InferenceSession(f, providers=providers)
    T_ph, T_fr = 10, 100
    spk = emb(next(d.glob('*.Yousa_Normal.emb')))
    feeds = dict(
        tokens=np.array([[3] * T_ph], dtype=np.int64),
        languages=np.array([[3] * T_ph], dtype=np.int64),
        durations=np.array([[T_fr // T_ph] * T_ph], dtype=np.int64),
        f0=np.full((1, T_fr), 440.0, dtype=np.float32),
        breathiness=np.full((1, T_fr), -40.0, dtype=np.float32),
        voicing=np.full((1, T_fr), -20.0, dtype=np.float32),
        tension=np.full((1, T_fr), 0.0, dtype=np.float32),
        spk_embed=spk,
        steps=np.array(4, dtype=np.int64),
    )
    feeds = {k: v for k, v in feeds.items() if k in {i.name for i in s.get_inputs()}}
    out = s.run(None, feeds)[0]
    print('acoustic   ->', out.shape, out.dtype, 'finite:', np.isfinite(out).all(),
          'rms:', float(np.sqrt((out ** 2).mean())))


def run_pitch():
    d = ROOT / 'artifacts' / '_onnx_test' / 'pitch'
    ling = ort.InferenceSession(str(d / '_onnx_dummy_pitch.linguistic.onnx'), providers=providers)
    pitch = ort.InferenceSession(str(d / '_onnx_dummy_pitch.pitch.onnx'), providers=providers)
    T_ph, T_fr, T_n = 10, 100, 10
    spk = emb(next(d.glob('*.Yousa_Normal.emb')))
    enc, masks = ling.run(['encoder_out', 'x_masks'], dict(
        tokens=np.array([[3] * T_ph], dtype=np.int64),
        languages=np.array([[3] * T_ph], dtype=np.int64),
        ph_dur=np.array([[T_fr // T_ph] * T_ph], dtype=np.int64),
    ))
    feeds = dict(
        encoder_out=enc,
        ph_dur=np.array([[T_fr // T_ph] * T_ph], dtype=np.int64),
        note_midi=np.full((1, T_n), 69.0, dtype=np.float32),
        note_rest=np.zeros((1, T_n), dtype=np.bool_),
        note_dur=np.full((1, T_n), T_fr // T_n, dtype=np.int64),
        pitch=np.full((1, T_fr), 440.0, dtype=np.float32),
        expr=np.ones((1, T_fr), dtype=np.float32),
        retake=np.ones((1, T_fr), dtype=np.bool_),
        spk_embed=spk,
        steps=np.array(4, dtype=np.int64),
    )
    feeds = {k: v for k, v in feeds.items() if k in {i.name for i in pitch.get_inputs()}}
    out = pitch.run(None, feeds)[0]
    print('pitch      ->', out.shape, out.dtype, 'finite:', np.isfinite(out).all(),
          'min/mean/max: %.2f/%.2f/%.2f' % (out.min(), out.mean(), out.max()))


def run_variance():
    d = ROOT / 'artifacts' / '_onnx_test' / 'variance'
    ling = ort.InferenceSession(str(d / '_onnx_dummy_variance.linguistic.onnx'), providers=providers)
    var = ort.InferenceSession(str(d / '_onnx_dummy_variance.variance.onnx'), providers=providers)
    T_ph, T_fr = 10, 100
    spk = emb(next(d.glob('*.Yousa_Normal.emb')))
    enc, masks = ling.run(['encoder_out', 'x_masks'], dict(
        tokens=np.array([[3] * T_ph], dtype=np.int64),
        languages=np.array([[3] * T_ph], dtype=np.int64),
        ph_dur=np.array([[T_fr // T_ph] * T_ph], dtype=np.int64),
    ))
    feeds = dict(
        encoder_out=enc,
        ph_dur=np.array([[T_fr // T_ph] * T_ph], dtype=np.int64),
        pitch=np.full((1, T_fr), 440.0, dtype=np.float32),
        breathiness=np.full((1, T_fr), -40.0, dtype=np.float32),
        voicing=np.full((1, T_fr), -20.0, dtype=np.float32),
        tension=np.full((1, T_fr), 0.0, dtype=np.float32),
        retake=np.ones((1, T_fr, 3), dtype=np.bool_),
        spk_embed=spk,
        steps=np.array(4, dtype=np.int64),
    )
    feeds = {k: v for k, v in feeds.items() if k in {i.name for i in var.get_inputs()}}
    outs = var.run(None, feeds)
    print('variance   ->', [o.shape for o in outs], 'finite:', all(np.isfinite(o).all() for o in outs))


if __name__ == '__main__':
    run_acoustic()
    run_pitch()
    run_variance()
