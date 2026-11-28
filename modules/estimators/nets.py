"""R3MOE curve estimator backbone.

Adapted from https://github.com/KakaruHayate/R3MOE (lib/nets.py) so that the
released ``experiments/0508_s2k_noise_aug_0.15/ema_model_4.pt`` checkpoint can
be loaded without pulling in the whole training repository.
"""
import torch
import torch.nn as nn


class BiLSTMCurveEstimator(nn.Module):
    def __init__(
            self,
            in_dims: int,
            vmin: float = 0.,
            vmax: float = 1.,
            conv_dims: int = 256,
            hidden_dims: int = 512,
            n_layers: int = 2,
            conv_dropout: float = 0.2,
            num_speakers: int = 50,
    ):
        super().__init__()
        self.input_channels = in_dims
        self.hidden_dims = hidden_dims
        self.n_layers = n_layers
        self.vmin = vmin
        self.vmax = vmax

        self.input_stack = nn.Sequential(
            nn.Conv1d(in_dims, conv_dims, 3, 1, 1, bias=False),
            nn.GroupNorm(4, conv_dims),
            nn.LeakyReLU(),
            nn.Dropout(conv_dropout),
            nn.Conv1d(conv_dims, conv_dims, 3, 1, 1, bias=False)
        )
        self.rnn = nn.LSTM(
            input_size=conv_dims,
            hidden_size=hidden_dims,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True
        )
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dims * 2, hidden_dims),
            nn.ReLU(),
            nn.Linear(hidden_dims, 1),
            nn.Sigmoid()
        )

        # Per-speaker post scaling from R3MOE.  The released checkpoint stores
        # this as an Embedding named ``k_filter`` (weight shape [num_speakers, 1]).
        self.p0 = (0.0 - self.vmin) / (self.vmax - self.vmin)
        self.k_filter = nn.Embedding(num_speakers, 1)
        nn.init.constant_(self.k_filter.weight, 0.0)

    def forward(self, x: torch.Tensor, spk_id: torch.Tensor = None) -> torch.Tensor:
        self.rnn.flatten_parameters()
        x = self.input_stack(x.transpose(-1, -2)).transpose(-1, -2)
        x, _ = self.rnn(x)
        x = self.output_proj(x)
        if spk_id is not None:
            k_filter = self.k_filter(spk_id).view(-1, 1, 1)
            k_filter = 0.5 + 1.5 * torch.sigmoid(k_filter)
            k_filter = torch.clamp(k_filter, min=0.3, max=2.5)
            x = (x - self.p0) * k_filter + self.p0
        return x.squeeze(-1)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.vmin) / (self.vmax - self.vmin)
        return x.clamp(0., 1.)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.vmax - self.vmin) + self.vmin

    def infer(self, x: torch.Tensor) -> torch.Tensor:
        return self.denormalize(self.forward(x))
