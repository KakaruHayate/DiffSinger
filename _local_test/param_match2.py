"""Param-count parity check: LYNXNet2 (default configs) vs DiT (analytic formula)."""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from utils.hparams import hparams

hparams['hidden_size'] = 384

from modules.backbones.lynxnet2 import LYNXNet2

HIDDEN = 384
TARGETS = {
    'acoustic': dict(in_dims=128, n_feats=1),
    'pitch': dict(in_dims=64, n_feats=1),
    'variance': dict(in_dims=72, n_feats=3),
}
LYNX_ARGS = {
    'acoustic': dict(num_channels=1024, num_layers=6, kernel_size=31, use_conditioner_cache=True),
    'pitch': dict(num_channels=512, num_layers=6, kernel_size=31, use_conditioner_cache=True),
    'variance': dict(num_channels=384, num_layers=6, kernel_size=31, use_conditioner_cache=True),
}


def nparams(m):
    return sum(p.numel() for p in m.parameters())


print('=== LYNXNet2 default backbone params ===')
targets = {}
for name, cfg in TARGETS.items():
    m = LYNXNet2(**cfg, **LYNX_ARGS[name])
    targets[name] = nparams(m)
    print(f'{name:10s} -> {targets[name]/1e6:8.3f} M')


def dit_params(in_dims, n_feats, layers, ch, heads=8, ff_mult=4, k=31, groups=16):
    f = in_dims * n_feats
    p = 0
    p += f * ch + ch                                    # input_projection
    p += HIDDEN * ch + ch                               # conditioner_projection (conv1d)
    p += 8 * ch * ch + 5 * ch                            # diffusion_embedding mlp
    p += 2 * (k * ch * ch // groups + ch)                # conv_pos_embed (2 convs)
    p += layers * (18 * ch * ch + 15 * ch)               # blocks
    p += 2 * ch * ch + 2 * ch                            # norm_out
    p += ch * f + f                                      # output_projection
    return p


print()
print('=== best DiT candidates (analytic) ===')
plan = {
    'acoustic': dict(layers_range=[6, 8, 10], ch_range=range(384, 1024, 16)),
    'pitch': dict(layers_range=[6, 8, 10], ch_range=range(192, 640, 8)),
    'variance': dict(layers_range=[6, 8, 10], ch_range=range(160, 512, 8)),
}
best_cfgs = {}
for name, cfg in TARGETS.items():
    tgt = targets[name]
    rows = []
    for layers, ch in itertools.product(plan[name]['layers_range'], plan[name]['ch_range']):
        heads = 8
        if ch % heads or (ch // heads) % 2:
            continue
        n = dit_params(cfg['in_dims'], cfg['n_feats'], layers, ch)
        rows.append((abs(n - tgt) / tgt, layers, ch, n))
    rows.sort()
    print(f'--- {name} (target {tgt/1e6:.3f} M) ---')
    for err, layers, ch, n in rows[:6]:
        print(f'  layers={layers:2d} ch={ch:4d} heads=8 dim_head={ch//8:2d} -> {n/1e6:8.3f} M ({err*100:+.2f}%)')
    best_cfgs[name] = rows[0]
