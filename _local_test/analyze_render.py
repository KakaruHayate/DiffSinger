"""Render quality: DiT vs LYNXNet2 vs the original dataset audio (log-mel metrics)."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa
import numpy as np
import soundfile as sf

SR = 44100
N_FFT, HOP, N_MELS = 2048, 512, 128
FMIN, FMAX = 40, 16000

SAMPLES = {
    'yousa_norm': dict(
        dit=ROOT / '_artifacts/ac/dit/yousa_norm.wav',
        lynx=ROOT / '_artifacts/ac/lynx/yousa_norm.wav',
        orig=pathlib.Path(r'J:\ds_dataset\ZH_0722_yousa_norm\yousa_0\wavs\Vox_3_06.wav')),
    'yousa_whisper': dict(
        dit=ROOT / '_artifacts/ac/dit/yousa_whisper/yousa_whisper.wav',
        lynx=ROOT / '_artifacts/ac/lynx/yousa_whisper/yousa_whisper.wav',
        orig=pathlib.Path(r'J:\ds_dataset\ZH_0722_yousa_norm\yousa_1\wavs\CODEY_Vox_3_13.wav')),
    'xiayezi': dict(
        dit=ROOT / '_artifacts/ac/dit/xiayezi/xiayezi.wav',
        lynx=ROOT / '_artifacts/ac/lynx/xiayezi/xiayezi.wav',
        orig=pathlib.Path(r'J:\ds_dataset\ZH_xiayezi_norm\zh\wavs\XYZ381.wav')),
    'hanser': dict(
        dit=ROOT / '_artifacts/ac/dit/hanser/hanser.wav',
        lynx=ROOT / '_artifacts/ac/lynx/hanser/hanser.wav',
        orig=pathlib.Path(r'J:\ds_dataset\ZH_hanser_dataset_fix_norm\wavs\hanser_197_0.wav')),
}


def load(wav):
    y, sr = sf.read(str(wav), dtype='float32')
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def logmel(y):
    y = np.ascontiguousarray(y, dtype=np.float32)
    m = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
        fmin=FMIN, fmax=FMAX, power=2.0,
    )
    return np.log(np.maximum(m, 1e-8))


def band_ratio(mel_db, f_lo=8000, f_hi=16000):
    freqs = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    lo = (freqs >= 200) & (freqs < 4000)
    hi = (freqs >= f_lo) & (freqs < f_hi)
    p = 10 ** (mel_db / 10)
    return float(p[hi].sum() / max(p[lo].sum(), 1e-12))


def centroid(mel_db):
    freqs = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    p = 10 ** (mel_db / 10)
    return float((p * freqs[:, None]).sum() / max(p.sum(), 1e-12))


def main():
    out = ROOT / '_artifacts' / 'analysis' / 'render'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, p in SAMPLES.items():
        y_dit, y_lynx, y_orig = load(p['dit']), load(p['lynx']), load(p['orig'])
        n = min(len(y_dit), len(y_lynx), len(y_orig))
        m_dit, m_lynx, m_orig = logmel(y_dit[:n]), logmel(y_lynx[:n]), logmel(y_orig[:n])
        rows.append(dict(
            tag=tag,
            dur=round(n / SR, 2),
            l1_dit_orig=float(np.abs(m_dit - m_orig).mean()),
            l1_lynx_orig=float(np.abs(m_lynx - m_orig).mean()),
            l1_dit_lynx=float(np.abs(m_dit - m_lynx).mean()),
            corr_orig_dit=float(np.corrcoef(m_dit.ravel(), m_orig.ravel())[0, 1]),
            corr_orig_lynx=float(np.corrcoef(m_lynx.ravel(), m_orig.ravel())[0, 1]),
            hf_dit=band_ratio(m_dit), hf_lynx=band_ratio(m_lynx), hf_orig=band_ratio(m_orig),
            centroid_dit=centroid(m_dit), centroid_lynx=centroid(m_lynx), centroid_orig=centroid(m_orig),
        ))
        print(f'{tag}: dur={n/SR:.2f}s  melL1(dit,orig)={rows[-1]["l1_dit_orig"]:.2f}  '
              f'melL1(lynx,orig)={rows[-1]["l1_lynx_orig"]:.2f}  '
              f'melL1(dit,lynx)={rows[-1]["l1_dit_lynx"]:.2f}  '
              f'corr_orig/ dit={rows[-1]["corr_orig_dit"]:.3f} lynx={rows[-1]["corr_orig_lynx"]:.3f}  '
              f'HF ratio dit/lynx/orig={rows[-1]["hf_dit"]:.3f}/{rows[-1]["hf_lynx"]:.3f}/{rows[-1]["hf_orig"]:.3f}')
        if tag == 'yousa_norm':
            fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, sharey=True)
            for ax, (name, m) in zip(axes, (('original', m_orig), ('LYNXNet2', m_lynx), ('DiT', m_dit))):
                im = ax.imshow(m, aspect='auto', origin='lower', cmap='magma')
                ax.set_title(name)
                ax.set_ylabel('mel bin')
                plt.colorbar(im, ax=ax)
            axes[-1].set_xlabel('frame')
            fig.suptitle(f'log-mel, {tag}')
            fig.tight_layout()
            fig.savefig(out / f'spectrogram_{tag}.png', dpi=120)
            plt.close(fig)

    # bar chart: mel L1 to the original audio
    fig, ax = plt.subplots(figsize=(9, 4))
    tags = [r['tag'] for r in rows]
    x = np.arange(len(tags))
    ax.bar(x - 0.18, [r['l1_dit_orig'] for r in rows], 0.36, label='DiT vs original')
    ax.bar(x + 0.18, [r['l1_lynx_orig'] for r in rows], 0.36, label='LYNXNet2 vs original')
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylabel('mean |log-mel difference|')
    ax.set_title('Render fidelity (same input curves / speaker)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'render_fidelity.png', dpi=130)
    plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    main()
