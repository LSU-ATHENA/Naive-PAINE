"""Three ways to hide a part of the prompt. They are used on training steps only.

Every text encoder has its own mask of shape (prompts, tokens), where True marks a real token.
"""
import torch


def drop_tokens(masks, rate, same_for_all_encoders):
    """Removes whole tokens by setting their mask to False.

    SDXL reads a prompt with two text encoders. They lose either the same tokens or different ones.
    A prompt that would lose all of its tokens keeps its last one, the end token.
    """
    shared_random = torch.rand(masks[0].shape, device=masks[0].device)

    new_masks = []
    for mask in masks:
        random = shared_random if same_for_all_encoders else torch.rand(mask.shape, device=mask.device)
        kept = mask & (random >= rate)

        is_last_token = mask & (mask.cumsum(1) == mask.sum(1, keepdim=True))
        nothing_left = ~kept.any(1, keepdim=True)
        new_masks.append(kept | (nothing_left & is_last_token))
    return new_masks


def drop_values(tokens, rate):
    """Keeps all tokens, but sets single numbers inside their vectors to zero."""
    is_dropped = torch.rand(tokens.shape, device=tokens.device) < rate
    return tokens.masked_fill(is_dropped, 0.0)
