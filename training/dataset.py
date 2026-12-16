from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from model.token_prompt_encoder import TokenBlock, TokenText

PROMPTS_PER_BLOCK = 250


@dataclass
class Split:
    text: torch.Tensor    # (prompts, text_dim), or a TokenText after use_all_tokens
    noise: torch.Tensor   # (prompts, 20 noises, 64)
    scores: torch.Tensor  # (prompts, 20 noises, 3 rewards)


def sort_by_length(prompt_ids, lengths):
    return torch.tensor(sorted(prompt_ids, key=lambda prompt_id: lengths[prompt_id]))


def load_splits(features_path, device):
    """Loads the train, val and test sets. They are small enough to stay on the GPU."""
    features = torch.load(features_path, map_location="cpu", weights_only=True)

    splits = {}
    for name, prompt_ids in features["splits"].items():
        # Sorting by length does not matter for the method. It fixes the row order, and the same seed
        # gives the same result only when the rows are in the same order.
        rows = sort_by_length(prompt_ids, features["prompt_lengths"])
        splits[name] = Split(
            text=features["text"][rows].to(device),
            noise=features["noise"][rows].to(device),
            scores=features["scores"][rows].to(device),
        )
    return splits


def make_token_block(tokens, lengths, token_dims, device):
    """tokens: one (length, sum of token_dims) tensor per prompt, lengths: (prompts, text encoders)"""
    padded = pad_sequence(tokens, batch_first=True)
    positions = torch.arange(padded.shape[1])
    masks = [(positions < encoder_lengths[:, None]).to(device) for encoder_lengths in lengths.T]
    return TokenBlock(list(padded.to(device).split(token_dims, dim=2)), masks)


def use_all_tokens(splits, features_path, device):
    """Replaces the text vectors of all splits by the tokens from prepare_tokens.py. Returns token_dims."""
    features = torch.load(features_path, map_location="cpu", weights_only=True)
    token_file = torch.load(features_path.with_name(f"{features_path.stem}_tokens.pt"), weights_only=True)
    tokens, lengths, token_dims = token_file["tokens"], token_file["lengths"], token_file["token_dims"]
    if lengths.max(1).values.tolist() != features["prompt_lengths"]:
        raise ValueError(f"{features_path} and its token file were made from different prompts")

    for name, prompt_ids in features["splits"].items():
        rows = sort_by_length(prompt_ids, features["prompt_lengths"])
        # Neighbouring rows have similar lengths, so small blocks need little padding.
        blocks = [
            make_token_block([tokens[i] for i in block_rows], lengths[block_rows], token_dims, device)
            for block_rows in rows.split(PROMPTS_PER_BLOCK)
        ]
        # The text vector starts with the diffusion model's part. The rest is from HPSv2.1 and PickScore.
        reward_text = splits[name].text[:, sum(token_dims):]
        splits[name].text = TokenText(blocks, reward_text)
    return token_dims
