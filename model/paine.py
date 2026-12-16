import torch
from torch import nn

from model.noise_encoder import NoiseEncoder
from model.prompt_encoder import PromptEncoder


class PAINE(nn.Module):
    """Predicted score of an image = average score of the prompt + difference made by the noise."""

    def __init__(self, text_dim):
        super().__init__()
        self.prompt_encoder = PromptEncoder(text_dim)
        self.noise_encoder = NoiseEncoder(text_dim)

        # Both encoders are trained on normalized scores. These values come from the training set
        # and turn the predictions back into real scores. They are saved together with the weights.
        self.register_buffer("mean_center", torch.zeros(()))
        self.register_buffer("mean_scale", torch.ones(()))
        self.register_buffer("noise_scale", torch.ones(()))

    def forward(self, text, pooled_noise):
        """text: (prompts, text_dim), pooled_noise: (prompts, noises, 64)"""
        encoded_text = self.prompt_encoder.encode(text)

        normalized_mean = self.prompt_encoder.readout(encoded_text).squeeze(-1)
        prompt_mean = normalized_mean * self.mean_scale + self.mean_center

        noise_difference = self.noise_encoder(encoded_text, pooled_noise) * self.noise_scale

        return prompt_mean, noise_difference
