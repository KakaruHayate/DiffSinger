"""Print a compact training status for the three DiT experiments."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = {
    'pitch': ROOT / '_train_dit_pitch.log',
    'variance': ROOT / '_train_dit_variance.log',
    'acoustic': ROOT / '_train_dit_acoustic.log',
}
STEP_RE = re.compile(r'\[([0-9:]+)<([0-9:]+),.*?steps=(\d+)')
LOSS_RE = re.compile(r'(\w+_loss)=([0-9.]+)')
CKPT_RE = re.compile(r'model_ckpt_steps_(\d+)\.ckpt')


def last_line(path):
    if not path.exists():
        return None
    with open(path, 'rb') as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 20000))
        data = f.read().decode('utf-8', errors='replace')
    lines = [ln for ln in data.splitlines() if ln.strip()]
    return lines[-1] if lines else None


for name, path in LOGS.items():
    exps = [ROOT / 'checkpoints' / f'dit_{name}']
    ckpts = []
    for exp in exps:
        if exp.exists():
            ckpts = sorted(int(m.group(1)) for p in exp.glob('model_ckpt_steps_*.ckpt')
                           for m in [CKPT_RE.search(p.name)] if m)
    line = last_line(path)
    if line is None:
        print(f'{name:9s} | not started')
        continue
    steps = STEP_RE.search(line)
    losses = ' '.join(f'{k}={v}' for k, v in LOSS_RE.findall(line)[:3])
    eta = f'epoch_eta={steps.group(2)}' if steps else ''
    print(f'{name:9s} | steps={steps.group(3) if steps else "?":>6s} {eta:18s} {losses} | ckpts={ckpts[-4:]}')
