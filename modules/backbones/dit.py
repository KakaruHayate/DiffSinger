"""Diffusion Transformer (DiT) backbone for DiffSinger.

Design is adapted from F5-TTS:
    https://github.com/SWivid/F5-TTS
    - src/f5_tts/model/backbones/dit.py  (DiT wrapper)
    - src/f5_tts/model/modules.py        (DiTBlock / AdaLayerNorm / ConvPositionEmbedding)

It is a drop-in replacement for ``LYNXNet2`` as the denoising backbone of the
pitch / variance / acoustic rectified-flow models, i.e. it exposes exactly the
same call signature::

    forward(spec, diffusion_step, cond, diffusion_step_2=None, mask=None)
        spec:   [B, F, M, T]   -- F * M = in_dims * n_feats
        step:   [B] or [B, 1]  -- already multiplied by ``time_scale_factor``
        cond:   [B, H, T]      -- frame-aligned encoder output
        mask:   [B, T] or None -- per-frame selector used by ``use_dual_timestep``
        return: [B, F, M, T]

Design notes (differences from F5-TTS, driven by DiffSinger / ONNX):
- There are no text tokens and no text encoder: SVS conditioning is the
  frame-aligned ``cond`` tensor of the FastSpeech2 encoder, injected additively
  after the input projection (same as LYNXNet2).
- ``use_dual_timestep`` is supported: when ``mask`` is given, the two timestep
  embeddings are blended per frame and the adaLN modulation becomes per-token.
- Training (and eager inference) use PyTorch's fused
  ``F.scaled_dot_product_attention``. The ONNX export path uses explicit
  matmul/softmax instead: the backbone is traced by the exporters, and during
  ``torch.jit.trace`` (``torch.jit.is_tracing()``) the manual branch is baked
  into the graph, so the exported ONNX model has no SDPA op. RoPE uses a runtime
  ``arange`` so that the exported graph stays valid for dynamic frame counts.
- Activation functions avoid ``SiLU`` (numerically fragile under the Muon/AdamW
  optimizer used here). F5-TTS's ``nn.Mish`` is kept: the ONNX exporter
  decomposes ``aten::mish`` into Softplus + Tanh + Mul, so it works on opset 17
  (verified: traced and scripted export, ONNX checker OK, ORT diff ~5e-7).
- Batches are padded to the longest sample in the batch. ``padding_mask``
  ([B, T], True = real frame), derived from ``mel2ph > 0`` by the top-level
  acoustic/variance models, hides padded frames from the attention softmax and
  zeroes them around the convolutional position embedding. Without it a global
  attention backbone leaks tail padding into the valid frames. At inference
  there is no padding (batch = 1, exact frame count), so ``None`` is passed -
  this keeps eager inference and the ONNX graph identical.
- When ``use_conditioner_cache`` is set, the conditioner projection is a
  ``Conv1d`` (as in LYNXNet2) so that the ONNX exporter can hoist it out of the
  denoising loop (``utils.onnx_helper.graph_extract_conditioner_projections``).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.commons.common_layers import (
    SinusoidalPosEmb, AdamWLinear, NHWCConv1d, default_conv_weight_init,
)


class RMSNorm(nn.Module):
    """RMSNorm without ``F.rms_norm`` so that it exports to ONNX opset 17."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return x * self.weight


def rotate_half(x):
    """Split the last dim in two halves and rotate them (GPT-NeoX style)."""
    x1, x2 = torch.split(x, x.size(-1) // 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding computed at runtime (ONNX dynamic-length safe)."""

    def __init__(self, dim, theta=10000.0):
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        # The buffers are never exported: the graph recomputes cos/sin from the
        # runtime sequence length, which keeps the ONNX model dynamic in T.
        # (Registries like F5-TTS precompute a table and slice it; slicing by a
        # traced Python int would bake the export length into the graph.)
        self.register_buffer('_dummy', torch.zeros(1), persistent=False)

    def forward(self, seq_len, device, dtype):
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        freqs = torch.cat((freqs, freqs), dim=-1)  # [T, dim]
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rotary_pos_emb(x, cos, sin):
    """
    :param x: [B, heads, T, head_dim]
    :param cos, sin: [T, head_dim]
    """
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos + rotate_half(x) * sin


class ConvPositionEmbedding(nn.Module):
    """Local convolutional position embedding (F5-TTS ``ConvPositionEmbedding``).

    Uses ``nn.Mish`` exactly like F5-TTS (SiLU is avoided; see the module
    docstring). ``nn.Mish`` exports to ONNX as Softplus + Tanh + Mul.
    """

    def __init__(self, dim, kernel_size=31, groups=16):
        super().__init__()
        assert kernel_size % 2 == 1, 'kernel_size must be odd'
        self.conv1d = nn.Sequential(
            NHWCConv1d(
                dim, dim, kernel_size, groups=groups, padding=kernel_size // 2,
                init_method=default_conv_weight_init
            ),
            nn.Mish(),
            NHWCConv1d(
                dim, dim, kernel_size, groups=groups, padding=kernel_size // 2,
                init_method=default_conv_weight_init
            ),
            nn.Mish(),
        )

    def forward(self, x, mask=None):
        """
        :param x: [B, T, C]
        :param mask: [B, T] bool, True for valid (non-padding) frames
        """
        x = x.transpose(1, 2)  # [B, C, T]
        if mask is not None:
            x = x.masked_fill(~mask[:, None, :], 0.0)
        x = self.conv1d(x)
        if mask is not None:
            x = x.masked_fill(~mask[:, None, :], 0.0)
        return x.transpose(1, 2)


class AdaLayerNorm(nn.Module):
    """Adaptive LayerNorm with 6-way modulation (F5-TTS ``AdaLayerNorm``)."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.act = nn.Mish()
        self.linear = nn.Linear(dim, dim * 6)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x, emb):
        """
        :param x: [B, T, C]
        :param emb: [B, C] (global) or [B, T, C] (per-frame / dual timestep)
        """
        mod = self.linear(self.act(emb))
        if mod.dim() == 2:
            mod = mod.unsqueeze(1)  # [B, C] -> [B, 1, C]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.split(
            mod, self.dim, dim=-1
        )
        x = self.norm(x) * (1 + scale_msa) + shift_msa
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class AdaLayerNormFinal(nn.Module):
    """Final adaLN (F5-TTS ``AdaLayerNorm_Final``), returns the modulated input."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.act = nn.Mish()
        self.linear = nn.Linear(dim, dim * 2)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x, emb):
        mod = self.linear(self.act(emb))
        if mod.dim() == 2:
            mod = mod.unsqueeze(1)
        scale, shift = torch.split(mod, self.dim, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class Attention(nn.Module):
    """Multi-head self-attention.

    Training/eager inference uses ``F.scaled_dot_product_attention`` (flash /
    memory-efficient kernels). While ``torch.jit.trace`` runs (the ONNX exporters
    trace the backbone before exporting it) the explicit matmul/softmax path is
    baked into the graph instead, because the TorchScript ONNX exporter has no
    SDPA lowering for opset 17.
    """

    def __init__(self, dim, num_heads, dim_head, dropout=0.0, qk_norm=False, use_sdpa=True):
        super().__init__()
        assert dim == num_heads * dim_head, \
            f'dim {dim} must equal num_heads {num_heads} * dim_head {dim_head}'
        self.dim = dim
        self.num_heads = num_heads
        self.dim_head = dim_head
        self.inner_dim = num_heads * dim_head
        self.scale = dim_head ** -0.5
        self.use_sdpa = use_sdpa
        self.dropout_p = float(dropout)

        self.to_q = nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=True)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=True)
        if qk_norm:
            self.q_norm = RMSNorm(dim_head)
            self.k_norm = RMSNorm(dim_head)
        else:
            self.q_norm = None
            self.k_norm = None
        self.to_out = nn.Linear(self.inner_dim, dim, bias=True)
        self.dropout = nn.Dropout(dropout) if float(dropout) > 0. else nn.Identity()

    def forward(self, x, rope=None, attn_mask=None):
        """
        :param x: [B, T, C]
        :param rope: optional (cos, sin) rotary embedding
        :param attn_mask: optional bool mask of shape [B, 1, 1, T] (True = keep);
            used to hide padded frames from the attention softmax
        """
        # x: [B, T, C]
        bsz, seq_len, _ = x.shape
        q = self.to_q(x).view(bsz, seq_len, self.num_heads, self.dim_head).transpose(1, 2)
        k = self.to_k(x).view(bsz, seq_len, self.num_heads, self.dim_head).transpose(1, 2)
        v = self.to_v(x).view(bsz, seq_len, self.num_heads, self.dim_head).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope is not None:
            cos, sin = rope
            q = apply_rotary_pos_emb(q, cos, sin)
            k = apply_rotary_pos_emb(k, cos, sin)

        if self.use_sdpa and not torch.jit.is_tracing():
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )
        else:
            # ONNX/TorchScript path: [B, heads, T, T]
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if attn_mask is not None:
                attn = attn.masked_fill(~attn_mask, float('-inf'))
            attn = torch.softmax(attn, dim=-1)
            attn = self.dropout(attn)
            out = torch.matmul(attn, v)  # [B, heads, T, dim_head]
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.inner_dim)
        return self.to_out(out)


class FeedForward(nn.Module):
    """GELU feed-forward (F5-TTS ``FeedForward``)."""

    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        self.ff = nn.Sequential(
            nn.Linear(dim, inner_dim),
            nn.GELU(),
            nn.Dropout(dropout) if float(dropout) > 0. else nn.Identity(),
            nn.Linear(inner_dim, dim),
        )

    def forward(self, x):
        return self.ff(x)


class DiTBlock(nn.Module):
    """F5-TTS ``DiTBlock``: adaLN -> self-attention -> adaLN -> feed-forward."""

    def __init__(self, dim, num_heads, dim_head, ff_mult=4, dropout=0.0, qk_norm=False,
                 use_sdpa=True):
        super().__init__()
        self.attn_norm = AdaLayerNorm(dim)
        self.attn = Attention(
            dim=dim, num_heads=num_heads, dim_head=dim_head,
            dropout=dropout, qk_norm=qk_norm, use_sdpa=use_sdpa
        )
        self.ff_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, mult=ff_mult, dropout=dropout)

    def forward(self, x, t, rope=None, attn_mask=None):
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(x, t)
        x = x + gate_msa * self.attn(norm, rope=rope, attn_mask=attn_mask)
        norm = self.ff_norm(x) * (1 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.ff(norm)
        return x


class DiT(nn.Module):
    """Diffusion Transformer backbone, a drop-in replacement for ``LYNXNet2``."""

    def __init__(
            self, in_dims, n_feats, *,
            num_layers=8, num_channels=512, num_heads=8, dim_head=None,
            ff_mult=4, dropout_rate=0.0,
            use_conditioner_cache=False,
            conv_pos_kernel_size=31, conv_pos_groups=16,
            use_rope=True, rope_theta=10000.0,
            qk_norm=False, use_sdpa=True, gradient_checkpointing=False,
    ):
        """
        :param in_dims: number of output channels (mel bins, repeat bins, ...)
        :param n_feats: number of output features (1 for acoustic / pitch)
        :param num_layers: number of DiT blocks
        :param num_channels: transformer hidden size
        :param num_heads: attention heads
        :param dim_head: per-head dimension; defaults to num_channels // num_heads
        :param ff_mult: feed-forward expansion factor
        :param use_conditioner_cache: use a Conv1d conditioner projection so that
            the ONNX exporter can cache it outside the denoising loop
        :param conv_pos_kernel_size: kernel size of the convolutional position embedding
        :param conv_pos_groups: groups of the convolutional position embedding
        :param use_rope: apply rotary position embedding to q/k
        :param qk_norm: apply RMSNorm to q/k
        :param use_sdpa: use fused ``F.scaled_dot_product_attention`` for training
            and eager inference; the ONNX/tracing path always falls back to the
            explicit matmul/softmax implementation
        :param gradient_checkpointing: recompute blocks during backward (training only)
        """
        super().__init__()
        self.in_dims = in_dims
        self.n_feats = n_feats
        self.num_channels = num_channels
        self.num_layers = num_layers
        self.gradient_checkpointing = gradient_checkpointing
        self.use_sdpa = use_sdpa

        if dim_head is None:
            dim_head = num_channels // num_heads
        assert num_heads * dim_head == num_channels, \
            f'num_heads {num_heads} * dim_head {dim_head} != num_channels {num_channels}'
        assert not use_rope or dim_head % 2 == 0, 'RoPE requires an even dim_head'
        self.num_heads = num_heads
        self.dim_head = dim_head

        # input/noise projection: [B, T, F * M] -> [B, T, C]
        self.input_projection = nn.Linear(in_dims * n_feats, num_channels)

        # frame-aligned FastSpeech2 conditioning, [B, H, T] -> [B, C, T]
        self.use_conditioner_cache = use_conditioner_cache
        if self.use_conditioner_cache:
            # Conv1d is used for condition cache compatibility (see ONNX exporter)
            self.conditioner_projection = nn.Conv1d(
                _hidden_size(), num_channels, 1
            )
        else:
            self.conditioner_projection = nn.Linear(_hidden_size(), num_channels)

        # timestep embedding, [B] -> [B, C]
        self.diffusion_embedding = nn.Sequential(
            SinusoidalPosEmb(num_channels),
            nn.Linear(num_channels, num_channels * 4),
            nn.GELU(),
            nn.Linear(num_channels * 4, num_channels),
        )

        self.conv_pos_embed = ConvPositionEmbedding(
            num_channels, kernel_size=conv_pos_kernel_size, groups=conv_pos_groups
        )

        self.use_rope = use_rope
        self.rotary_embed = RotaryEmbedding(dim_head, theta=rope_theta) if use_rope else None

        self.transformer_blocks = nn.ModuleList([
            DiTBlock(
                dim=num_channels, num_heads=num_heads, dim_head=dim_head,
                ff_mult=ff_mult, dropout=dropout_rate, qk_norm=qk_norm,
                use_sdpa=use_sdpa
            )
            for _ in range(num_layers)
        ])

        self.norm_out = AdaLayerNormFinal(num_channels)
        self.output_projection = AdamWLinear(num_channels, in_dims * n_feats)

        self._initialize_weights()

    def _initialize_weights(self):
        # Zero-out the adaLN modulation (F5-TTS). Every block then starts as an
        # identity mapping and the gates learn to open during training.
        for block in self.transformer_blocks:
            nn.init.constant_(block.attn_norm.linear.weight, 0)
            nn.init.constant_(block.attn_norm.linear.bias, 0)
        # Zero-out the output layers.
        nn.init.constant_(self.norm_out.linear.weight, 0)
        nn.init.constant_(self.norm_out.linear.bias, 0)
        nn.init.constant_(self.output_projection.weight, 0)
        nn.init.zeros_(self.output_projection.bias)

    def _embed_timestep(self, diffusion_step):
        if diffusion_step.dim() > 1:
            diffusion_step = diffusion_step.reshape(-1)
        return self.diffusion_embedding(diffusion_step)

    def forward(self, spec, diffusion_step, cond, diffusion_step_2=None, mask=None,
                padding_mask=None):
        """
        :param spec: [B, F, M, T]
        :param diffusion_step: [B] or [B, 1]
        :param cond: [B, H, T]
        :param diffusion_step_2: same as ``diffusion_step``, used with ``mask``
        :param mask: [B, T] selector of the second timestep (dual timestep)
        :param padding_mask: [B, T] bool, True for valid frames. Frames that are
            padding are hidden from the attention softmax and zeroed around the
            convolutional position embedding. ``None`` means "all frames valid"
            (eager inference / ONNX export).
        :return: [B, F, M, T]
        """
        if self.n_feats == 1:
            x = spec[:, 0]  # [B, M, T]
        else:
            x = spec.flatten(start_dim=1, end_dim=2)  # [B, F * M, T]

        x = self.input_projection(x.transpose(1, 2))  # [B, T, C]

        if self.use_conditioner_cache:
            x = x + self.conditioner_projection(cond).transpose(1, 2)
        else:
            x = x + self.conditioner_projection(cond.transpose(1, 2))

        keep = None
        attn_mask = None
        if padding_mask is not None:
            keep = padding_mask.to(torch.bool)
            # A sample with no valid frame cannot happen in practice, but guard
            # against an all-masked softmax row (which would produce NaNs).
            keep = keep | (~keep.any(dim=1, keepdim=True))
            attn_mask = keep[:, None, None, :]  # [B, 1, 1, T]

        x = x + self.conv_pos_embed(x, mask=keep)

        t = self._embed_timestep(diffusion_step)  # [B, C]
        if mask is not None:
            t2 = self._embed_timestep(diffusion_step_2)
            mask_t = mask.to(t.dtype).unsqueeze(-1)  # [B, T, 1]
            t = t[:, None, :] + (t2 - t)[:, None, :] * mask_t  # [B, T, C]

        rope = None
        if self.rotary_embed is not None:
            rope = self.rotary_embed(x.shape[1], x.device, x.dtype)

        if self.gradient_checkpointing and self.training:
            for block in self.transformer_blocks:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, t, rope, attn_mask, use_reentrant=False
                )
        else:
            for block in self.transformer_blocks:
                x = block(x, t, rope=rope, attn_mask=attn_mask)

        x = self.norm_out(x, t)
        x = self.output_projection(x).transpose(1, 2)  # [B, F * M, T]

        if self.n_feats == 1:
            x = x[:, None, :, :]
        else:
            # Using reshape instead of unflatten for ONNX export compatibility
            x = x.reshape(-1, self.n_feats, self.in_dims, x.shape[2])
        return x


def _hidden_size():
    from utils.hparams import hparams
    return hparams['hidden_size']
