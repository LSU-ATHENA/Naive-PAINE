from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from model.drop_token import drop_tokens, drop_values
from model.prompt_encoder import PromptEncoder

DROP_MODES = [None, "token", "encoder", "element"]


@dataclass
class TokenBlock:
    """A group of prompts, padded to the longest one. The lists have one entry per text encoder."""
    tokens: list  # (prompts, tokens, token_dim)
    masks: list   # (prompts, tokens), True for real tokens


@dataclass
class TokenText:
    """The same prompts as a text vector, with all tokens of the diffusion model's text encoder."""
    blocks: list
    reward_text: torch.Tensor  # (prompts, 2048), the HPSv2.1 and PickScore vectors


class AttentionPooling(nn.Module):
    """Averages the tokens of a prompt. The weight of each token is learned."""

    def __init__(self, token_dim):
        super().__init__()
        self.norm = nn.LayerNorm(token_dim)
        self.importance = nn.Linear(token_dim, 1)

    def forward(self, tokens, mask):
        tokens = self.norm(tokens.float())
        importance = self.importance(tokens).squeeze(-1)
        # Padding and dropped tokens get a weight of exactly zero.
        weights = importance.masked_fill(~mask, float("-inf")).softmax(dim=1)
        return torch.bmm(weights.unsqueeze(1), tokens).squeeze(1)


class TokenPromptEncoder(PromptEncoder):
    """A prompt encoder that reads all tokens instead of one summary vector.

    drop_mode:
        None       nothing is dropped
        "token"    both text encoders of SDXL lose the same tokens
        "encoder"  the two text encoders lose different tokens (same as "token" if there is only one)
        "element"  single numbers inside the token vectors become zero
    """

    def __init__(self, text_dim, token_dims, drop_mode, drop_rate):
        # The tokens are dropped here, so the dropout on the text vector is turned off.
        super().__init__(text_dim, input_dropout=0.0)
        if drop_mode not in DROP_MODES:
            raise ValueError(f"drop_mode is {drop_mode!r}, expected one of {DROP_MODES}")
        self.poolings = nn.ModuleList(AttentionPooling(token_dim) for token_dim in token_dims)
        self.drop_mode = drop_mode
        self.drop_rate = drop_rate

    def pool_block(self, block):
        """Returns one vector per prompt: (prompts, sum of token_dims)"""
        tokens, masks = block.tokens, block.masks

        if self.training and self.drop_mode in ("token", "encoder"):
            masks = drop_tokens(masks, self.drop_rate, same_for_all_encoders=(self.drop_mode == "token"))
        elif self.training and self.drop_mode == "element":
            tokens = [drop_values(t, self.drop_rate) for t in tokens]

        pooled = [pooling(t, mask) for pooling, t, mask in zip(self.poolings, tokens, masks)]
        return torch.cat(pooled, dim=1)

    def encode(self, text):
        """text is a TokenText. After pooling, the steps are the same as for a text vector."""
        diffusion_text = torch.cat([self.pool_block(block) for block in text.blocks])
        diffusion_text = F.layer_norm(diffusion_text, diffusion_text.shape[-1:])
        return super().encode(torch.cat([diffusion_text, text.reward_text], dim=1))
