# DiT backbone (experimental)

This branch replaces the `LYNXNet2` denoising backbone of DiffSinger's pitch /
variance / acoustic rectified-flow models with a **Diffusion Transformer (DiT)**
adapted from [F5-TTS](https://github.com/SWivid/F5-TTS)
(`src/f5_tts/model/backbones/dit.py` + `src/f5_tts/model/modules.py`).

The goal of this experiment is not an optimal architecture: it is a controlled
backbone swap that keeps everything else (FastSpeech2 encoders, reflow sampling,
conditioning, losses) unchanged, with **comparable parameter counts** to the
default `LYNXNet2` backbones and **working ONNX export**, so that the trained
weights can be used for interpretability work afterwards.

- Code: [`modules/backbones/dit.py`](../modules/backbones/dit.py)
- Backbone id: `backbone_type: dit`
- Configs: [`configs/dit_acoustic.yaml`](../configs/dit_acoustic.yaml),
  [`configs/dit_pitch.yaml`](../configs/dit_pitch.yaml),
  [`configs/dit_variance.yaml`](../configs/dit_variance.yaml)

## Design

`DiT` exposes the same call signature as `LYNXNet2`, so it is a drop-in
replacement inside `RectifiedFlow` / `PitchRectifiedFlow` /
`MultiVarianceRectifiedFlow`:

```python
forward(spec, diffusion_step, cond, diffusion_step_2=None, mask=None)
    spec:  [B, F, M, T]    # F * M = in_dims * n_feats
    step:  [B] or [B, 1]   # already multiplied by time_scale_factor
    cond:  [B, H, T]       # frame-aligned FastSpeech2 encoder output
    mask:  [B, T]          # optional per-frame selector (use_dual_timestep)
    -> [B, F, M, T]
```

Architecture (F5-TTS DiT, adapted for SVS):

| Component | Implementation |
| --- | --- |
| Input | `Linear(in_dims*n_feats, C)` on the flattened spec, plus the frame-aligned `cond` projected by the *conditioner projection* |
| Conditioner projection | `Conv1d(hidden_size, C, 1)` when `use_conditioner_cache: true` (as in `LYNXNet2`, so the ONNX exporter can hoist it out of the denoising loop), otherwise `Linear` |
| Position | convolutional position embedding (2 depth-wise convs, k=31, hand-written Mish) **+ RoPE in attention** |
| Blocks | `num_layers` x F5 `DiTBlock`: adaLN-zero (6-way modulation) -> MHSA -> adaLN -> GELU feed-forward |
| Attention | plain q/k/v linears, optional qk-RMSNorm; fused `F.scaled_dot_product_attention` for training/eager, explicit `matmul -> softmax -> matmul` while tracing for ONNX |
| Timestep | sinusoidal embedding + 2-layer MLP, feeding every adaLN |
| Dual timestep | when `mask` is given the two timestep embeddings are blended **per frame**, so the adaLN modulation becomes per-token |
| Output | final adaLN -> `Linear(C, in_dims*n_feats)` (zero-initialized) |

Deviations from F5-TTS, all driven by DiffSinger's interface or ONNX export:

- no text tokens / text encoder: SVS conditioning is the frame-aligned encoder
  output `cond`;
- Mish is kept (`nn.Mish`, as in F5-TTS): the ONNX exporter decomposes
  `aten::mish` into `Softplus + Tanh + Mul`, so it exports on opset 17
  (verified for both traced and scripted modules, ONNX checker OK);
- `SiLU` is avoided entirely: it is numerically fragile together with the
  Muon/AdamW optimizer split used here (see the module docstring);
- RoPE cos/sin are computed at run time from `torch.arange(T)` instead of being
  sliced from a precomputed table, so the exported graph stays dynamic in the
  frame count;
- training and eager inference use fused `F.scaled_dot_product_attention`;
  the TorchScript ONNX exporters trace the backbone, and inside
  `torch.jit.trace` (`torch.jit.is_tracing()`) the module switches to the
  explicit matmul/softmax implementation, so the exported graph never contains
  an SDPA op and stays dynamic in the frame count;
- `use_dual_timestep` support (not present in F5-TTS);
- optional gradient checkpointing for training on small GPUs.

Initialization follows F5-TTS: adaLN modulation layers, the final adaLN and the
output projection are zero-initialized, so every block starts as an identity
mapping.

## Padding mask

Batches are padded to the longest sample. Because the DiT uses global
self-attention, padded tail frames would otherwise leak into the valid frames
(both as keys in the softmax and through the convolutional position embedding).
`DiT.forward` therefore accepts a `padding_mask` ([B, T], True = real frame):

- `DiffSingerAcoustic` / `DiffSingerVariance` derive it as `mel2ph > 0` and pass
  it through `RectifiedFlow` / `GaussianDiffusion` to the backbone (training
  paths only);
- padded frames are masked out of the attention softmax (SDPA `attn_mask`, or
  `-inf` in the manual/ONNX path) and zeroed before/after the conv position
  embedding;
- the same mask is passed on the inference paths. ONNX inference has no padding
  (batch = 1, frame count = sum of durations), so there the mask is simply not
  needed - the exported graph has no padding-mask ops; the "mask" nodes one can
  see in an exported graph are the retake/inpaint mask inputs and the
  FastSpeech2 / melody-encoder text padding masks, which belong to the
  pre-existing conditioning stack;
- inference padding is possible in eager mode only when a batch is padded
  (`max_val_batch_size > 1`) or via the `predict_dur` "inference from file" path,
  which pads `mel2ph` with zeros; the mask keeps such tail frames from
  contaminating the valid frames;
- `LYNXNet2` / `LYNXNet` / `WaveNet` accept and ignore the argument, so the
  wrapper can pass it regardless of the configured backbone.

Regression test: `_local_test/test_padding_mask.py` checks that arbitrary junk
in the padded tail does not change any valid-frame output when the mask is
passed (and does change it when it is not, as a control).

## Parameter parity

Backbone parameter counts against the default `LYNXNet2` configs
(`configs/acoustic.yaml`, `configs/variance.yaml`):

| Model | `LYNXNet2` default | DiT (`num_layers` x `num_channels`) | Δ |
| --- | ---: | ---: | ---: |
| pitch | 10.348 M (`6 x 512`) | 10.511 M (`8 x 256`, heads 8) | +1.6% |
| variance | 5.899 M (`6 x 384`, 3 curves x 24 bins) | 5.947 M (`8 x 192`, heads 8) | +0.8% |
| acoustic | 40.750 M (`6 x 1024`) | 41.781 M (`8 x 512`, heads 8) | +2.5% |

(`num_heads=8`, `ff_mult=4`, `conv_pos_groups=16` everywhere.)

## ONNX export

All three models export with the stock exporters (`scripts/export.py`) and run
in `onnxruntime`:

| Model | Artifact | Verified |
| --- | --- | --- |
| acoustic | one ONNX graph (`mel` out, 188 MB) | exports, runs, dynamic `n_frames` |
| pitch | `*.linguistic.onnx` + `*.pitch.onnx` | exports, runs, dynamic `n_frames` |
| variance | `*.linguistic.onnx` + `*.variance.onnx` | exports, runs, dynamic `n_frames` |

The DiT backbone is traced separately by the exporter, so the ONNX graph keeps
the expected dynamic frame axis. Backbone-level eager-vs-ONNX checks at
`T = 10 / 37 / 3` frames give `max|diff| = 0`.

Note: the exported `dsconfig.yaml` reports `use_key_shift_embed` /
`use_speed_embed` from the exporter flags. These experiments do not use those
embeddings, so export with `--freeze_gender 0 --freeze_velocity` to keep the
`dsconfig` consistent with the graph inputs.

## Training setup used for the first run

7 speakers (~155 min across 1536 utterances, after the train/valid split
1531/5) taken from the existing corpus: EN tiny singing voice,
`Yousa_Normal/Whisper/Bright/Cute/Classic`, `Yoko_Default`.

- acoustic: no shallow diffusion (the DiT predicts the mel directly), conditions
  on `breathiness` / `voicing` / `tension`, `8 x 512`, 16000 updates
- pitch: `predict_pitch` only, `8 x 256`, shares the variance binary data,
  10000 updates
- variance: `breathiness` / `voicing` / `tension`, no pitch, `8 x 192`, shares
  the variance binary data, 10000 updates

Small-GPU settings: full attention is O(T^2), so `max_batch_frames` is 6000
(acoustic) / 12000 (curves), `max_batch_size` 6 / 12, `ds_workers` 8, with
gradient checkpointing enabled. Measured on an RTX 2070 (8 GB): ~0.64 s/step
for the pitch model at ~6.2 GB GPU memory; the acoustic model needs the smaller
frame cap.

The two curve models share one binarized variance directory: it is produced with
`predict_pitch=True` so that it contains the note/pitch attributes of the pitch
model *and* the variance curves, and both models simply ignore the attributes
they do not use.

The custom dictionaries are **not committed** (`dictionaries/*.txt` is
git-ignored). The first run copied the four generated dictionaries of the
previous 50-speaker training run (`checkpoints/1115_acoustic/dictionary-*.txt`
in the old workspace) into `dictionaries/`; the 7-speaker subset does not cover
every dictionary phoneme, so the uncovered entries stay as unused embedding rows
(see `_local_test/binarize_prepare_data.py`, which downgrades only that coverage
check to a warning).

Commands:

```powershell
conda run -n diffsinger python _local_test\binarize_prepare_data.py --config configs\dit_acoustic.yaml --exp_name dit_acoustic
conda run -n diffsinger python _local_test\binarize_prepare_data.py --config configs\dit_variance.yaml --exp_name dit_variance
conda run -n diffsinger python scripts\train.py --config configs\dit_pitch.yaml --exp_name dit_pitch
conda run -n diffsinger python scripts\train.py --config configs\dit_variance.yaml --exp_name dit_variance
conda run -n diffsinger python scripts\train.py --config configs\dit_acoustic.yaml --exp_name dit_acoustic
conda run -n diffsinger python scripts\export.py acoustic --exp dit_acoustic --freeze_gender 0 --freeze_velocity --out artifacts\dit_acoustic
conda run -n diffsinger python scripts\export.py variance --exp dit_pitch --freeze_gender 0 --freeze_velocity --out artifacts\dit_pitch
conda run -n diffsinger python scripts\export.py variance --exp dit_variance --freeze_gender 0 --freeze_velocity --out artifacts\dit_variance
```

## Limitations / next steps

- The 7-speaker subset was chosen so that three from-scratch trainings fit the
  available single 8 GB GPU in reasonable time; quality is expected to be below
  the 50-speaker `LYNXNet2` production models.
- Full (global) self-attention is used; no windowed/local attention, no
  attention-mask support for padded frames (batches are padded, but the DiT
  currently attends to padded frames as well, exactly like `LYNXNet2` does for
  its convolutions).
- The pitch/variance/acoustic models are trained separately (classic 3-model
  pipeline). Duration is not part of this experiment.
