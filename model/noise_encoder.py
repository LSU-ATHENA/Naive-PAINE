import math

import torch
from torch import nn
from torch.nn import functional as F

GRID_SIZE = 4
POOLED_NOISE_DIM = 4 * GRID_SIZE * GRID_SIZE  # 4 latent channels


def pool_noise(noise):
    """Shrinks each noise from (4, 128, 128) to 64 numbers by averaging over a 4x4 grid.

    Averaging many independent values makes the result very small, so it is scaled back to a
    standard deviation of 1.
    """
    height, width = noise.shape[-2:]
    values_per_cell = height * width / GRID_SIZE**2

    cell_averages = F.adaptive_avg_pool2d(noise.float(), GRID_SIZE)
    return (cell_averages * math.sqrt(values_per_cell)).flatten(1)


class NoiseEncoder(nn.Module):
    """Predicts how much better or worse each noise is than the average noise of the same prompt.

    The score of a noise is its dot product with a direction. One direction is shared by all
    prompts, and the text adds a small prompt-specific change to it.
    """

    def __init__(self, text_dim, text_scale=0.1, text_dropout=0.3, dropout=0.1):
        super().__init__()
        self.text_scale = text_scale
        self.common_direction = nn.Parameter(torch.zeros(POOLED_NOISE_DIM))
        self.text_dropout = nn.Dropout(text_dropout)
        self.text_to_direction = nn.Linear(text_dim, POOLED_NOISE_DIM, bias=False)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.text_to_direction.weight)

    def forward(self, encoded_text, pooled_noise):
        """encoded_text: (prompts, text_dim), pooled_noise: (prompts, noises, 64) -> (prompts, noises)"""
        text = self.text_dropout(F.normalize(encoded_text, dim=-1))
        direction = self.common_direction + self.text_scale * self.text_to_direction(text)
        direction = self.dropout(direction)

        return torch.bmm(pooled_noise, direction.unsqueeze(2)).squeeze(2)
