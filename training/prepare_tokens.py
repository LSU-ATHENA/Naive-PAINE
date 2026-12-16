"""Optional: saves all tokens of every prompt. Only needed when TOKEN_SETTINGS in config.py is used."""
import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import CLIPTokenizer

from config import DIFFUSION_MODELS
from model.text_vectors import CLIP_L_DIM, clip_end_positions
from training.prepare_features import read_prompts


def read_tokens(dm, embeds_folder, prompts):
    """Returns the real tokens of every prompt and their number in each text encoder."""
    settings = DIFFUSION_MODELS[dm]
    if settings["text_encoder"] == "clip":
        tokenizers = [
            CLIPTokenizer.from_pretrained(settings["repo"], subfolder="tokenizer"),
            CLIPTokenizer.from_pretrained(settings["repo"], subfolder="tokenizer_2"),
        ]

    all_tokens, lengths = [], []
    for prompt_id, prompt in enumerate(tqdm(prompts, desc=f"{dm} tokens")):
        saved = torch.load(embeds_folder / f"p{prompt_id:04d}.pt", map_location="cpu", weights_only=True)

        if settings["text_encoder"] == "clip":
            # Position 0 is the start token, which is the same for every prompt.
            end_positions = clip_end_positions(prompt, tokenizers)
            tokens = saved["prompt_embeds"][0][1:max(end_positions) + 1].clone()
            lengths.append(end_positions)
        else:
            suffix = "_2" if dm == "hunyuan_dit" else ""
            attention_mask = saved[f"prompt_attention_mask{suffix}"][0].bool()
            tokens = saved[f"prompt_embeds{suffix}"][0][attention_mask]
            lengths.append([len(tokens)])
        all_tokens.append(tokens.half())

    return all_tokens, torch.tensor(lengths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True, help="folder with hpm/ and hpm_prompts_5k/")
    parser.add_argument("--out", type=Path, default=Path("features"))
    parser.add_argument("--dms", nargs="+", choices=list(DIFFUSION_MODELS), default=list(DIFFUSION_MODELS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    prompts, _ = read_prompts(args.dataset / "hpm_prompts_5k")
    for dm in args.dms:
        output_path = args.out / f"{dm}_tokens.pt"
        if output_path.exists():
            print(f"{output_path} already exists, skipped")
            continue

        tokens, lengths = read_tokens(dm, args.dataset / "hpm" / dm / "embeds", prompts)
        token_dim = tokens[0].shape[1]
        is_clip = DIFFUSION_MODELS[dm]["text_encoder"] == "clip"
        token_dims = [CLIP_L_DIM, token_dim - CLIP_L_DIM] if is_clip else [token_dim]
        torch.save(dict(tokens=tokens, lengths=lengths, token_dims=token_dims), output_path)
        print(f"saved {output_path}: {sum(len(t) for t in tokens)} tokens, token_dims {token_dims}")


if __name__ == "__main__":
    main()
