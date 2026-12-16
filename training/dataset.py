from dataclasses import dataclass

import torch


@dataclass
class Split:
    text: torch.Tensor    # (prompts, text_dim)
    noise: torch.Tensor   # (prompts, 20 noises, 64)
    scores: torch.Tensor  # (prompts, 20 noises, 3 rewards)


def load_splits(features_path, device):
    """Loads the train, val and test sets. They are small enough to stay on the GPU."""
    features = torch.load(features_path, map_location="cpu", weights_only=True)
    lengths = features["prompt_lengths"]

    splits = {}
    for name, prompt_ids in features["splits"].items():
        # Sorting by length does not matter for the method. It fixes the row order, and the same seed
        # gives the same result only when the rows are in the same order.
        rows = torch.tensor(sorted(prompt_ids, key=lambda prompt_id: lengths[prompt_id]))
        splits[name] = Split(
            text=features["text"][rows].to(device),
            noise=features["noise"][rows].to(device),
            scores=features["scores"][rows].to(device),
        )
    return splits
