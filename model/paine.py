import torch
from torch import nn

from model.noise_encoder import NoiseEncoder
from model.prompt_encoder import PromptEncoder
from model.token_prompt_encoder import TokenPromptEncoder


class PAINE(nn.Module):
    """Predicted score of an image = average score of the prompt + difference made by the noise."""

    def __init__(self, text_dim, token_dims=None, token_settings=None):
        super().__init__()
        if token_settings is None:
            self.prompt_encoder = PromptEncoder(text_dim)
        else:
            self.prompt_encoder = TokenPromptEncoder(text_dim, token_dims, **token_settings)
        self.noise_encoder = NoiseEncoder(text_dim)

        # Both encoders are trained on normalized scores. These values come from the training set
        # and turn the predictions back into real scores. They are saved together with the weights.
        self.register_buffer("mean_center", torch.zeros(()))
        self.register_buffer("mean_scale", torch.ones(()))
        self.register_buffer("noise_scale", torch.ones(()))

    def forward(self, text, pooled_noise):
        """text: (prompts, text_dim) or a TokenText, pooled_noise: (prompts, noises, 64)"""
        encoded_text = self.prompt_encoder.encode(text)

        normalized_mean = self.prompt_encoder.readout(encoded_text).squeeze(-1)
        prompt_mean = normalized_mean * self.mean_scale + self.mean_center

        noise_difference = self.noise_encoder(encoded_text, pooled_noise) * self.noise_scale

        return prompt_mean, noise_difference
