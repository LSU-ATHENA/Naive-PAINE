"""Turns the generated dataset into one small file per diffusion model, so training never loads images."""
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import CLIPTokenizer

from config import DIFFUSION_MODELS, NOISE_SHAPE, REWARDS
from model.noise_encoder import POOLED_NOISE_DIM, pool_noise
from model.text_vectors import (
    HPSTextEncoder,
    PickScoreTextEncoder,
    clip_end_positions,
    clip_text_vector,
    combine_text_vectors,
    t5_text_vector,
)

NUM_PROMPTS = 5000
NOISES_PER_PROMPT = 20
FIRST_NOISE_SEED = 1_000_000
TEXT_BATCH_SIZE = 128


def get_noise_seed(prompt_id, sample_id):
    return FIRST_NOISE_SEED + NOISES_PER_PROMPT * prompt_id + sample_id


def read_prompts(folder):
    rows = json.loads((folder / "prompts_5k.json").read_text())
    prompts = [row["prompt"] for row in rows]

    split_file = json.loads((folder / "splits.json").read_text())
    splits = {name: split_file[f"{name}_prompt_ids"] for name in ("train", "val", "test")}

    all_ids = splits["train"] + splits["val"] + splits["test"]
    if len(prompts) != NUM_PROMPTS or sorted(all_ids) != list(range(NUM_PROMPTS)):
        raise ValueError(f"{folder}: every one of the {NUM_PROMPTS} prompts must be in exactly one split")
    return prompts, splits


def read_scores(metadata_path, prompts):
    """Returns the scores of all images: (prompts, noises, rewards)."""
    scores = torch.full((NUM_PROMPTS, NOISES_PER_PROMPT, len(REWARDS)), float("nan"))

    with metadata_path.open() as file:
        for line in file:
            row = json.loads(line)
            prompt_id, sample_id = row["prompt_id"], row["sample_idx"]
            if row["prompt"] != prompts[prompt_id] or row["noise_seed"] != get_noise_seed(prompt_id, sample_id):
                raise ValueError(f"{metadata_path}: wrong prompt or noise seed at {prompt_id}, {sample_id}")
            scores[prompt_id, sample_id] = torch.tensor([row["pick_score"], row["hpsv2"] * 100, row["image_reward"]])

    if not torch.isfinite(scores).all():
        raise ValueError(f"{metadata_path}: some images have no score")
    return scores


def make_pooled_noises():
    """Draws the training noises again from their seeds. All diffusion models used the same noises."""
    pooled_noises = torch.empty(NUM_PROMPTS, NOISES_PER_PROMPT, POOLED_NOISE_DIM)
    for prompt_id in tqdm(range(NUM_PROMPTS), desc="noises"):
        noises = []
        for sample_id in range(NOISES_PER_PROMPT):
            generator = torch.Generator().manual_seed(get_noise_seed(prompt_id, sample_id))
            # The images were generated in half precision.
            noises.append(torch.randn(NOISE_SHAPE, generator=generator).half())
        pooled_noises[prompt_id] = pool_noise(torch.stack(noises))
    return pooled_noises


def encode_in_batches(encoder, prompts):
    batches = []
    for start in range(0, len(prompts), TEXT_BATCH_SIZE):
        batch = prompts[start:start + TEXT_BATCH_SIZE]
        batches.append(encoder.encode(batch).cpu())
    return torch.cat(batches)


def read_diffusion_text(dm, embeds_folder, prompts):
    """Returns the diffusion model's own text vector and the number of tokens of every prompt."""
    settings = DIFFUSION_MODELS[dm]
    if settings["text_encoder"] == "clip":
        tokenizers = [
            CLIPTokenizer.from_pretrained(settings["repo"], subfolder="tokenizer"),
            CLIPTokenizer.from_pretrained(settings["repo"], subfolder="tokenizer_2"),
        ]

    vectors, lengths = [], []
    for prompt_id, prompt in enumerate(tqdm(prompts, desc=f"{dm} text")):
        saved = torch.load(embeds_folder / f"p{prompt_id:04d}.pt", map_location="cpu", weights_only=True)

        if settings["text_encoder"] == "clip":
            end_positions = clip_end_positions(prompt, tokenizers)
            vectors.append(clip_text_vector(saved["prompt_embeds"][0], end_positions))
            lengths.append(max(end_positions))
        else:
            # Hunyuan-DiT has a CLIP and a T5 encoder. Its T5 output is saved with the suffix "_2".
            suffix = "_2" if dm == "hunyuan_dit" else ""
            attention_mask = saved[f"prompt_attention_mask{suffix}"][0]
            vectors.append(t5_text_vector(saved[f"prompt_embeds{suffix}"][0], attention_mask))
            lengths.append(int(attention_mask.sum()))

    return torch.stack(vectors), lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True, help="folder with hpm/ and hpm_prompts_5k/")
    parser.add_argument("--out", type=Path, default=Path("features"))
    parser.add_argument("--dms", nargs="+", choices=list(DIFFUSION_MODELS), default=list(DIFFUSION_MODELS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prompts, splits = read_prompts(args.dataset / "hpm_prompts_5k")

    hps_vectors = encode_in_batches(HPSTextEncoder(device), prompts)
    pick_vectors = encode_in_batches(PickScoreTextEncoder(device), prompts)
    pooled_noises = make_pooled_noises()

    for dm in args.dms:
        output_path = args.out / f"{dm}.pt"
        if output_path.exists():
            print(f"{output_path} already exists, skipped")
            continue

        dm_folder = args.dataset / "hpm" / dm
        diffusion_vectors, lengths = read_diffusion_text(dm, dm_folder / "embeds", prompts)
        features = dict(
            text=combine_text_vectors(diffusion_vectors, hps_vectors, pick_vectors),
            noise=pooled_noises,
            scores=read_scores(dm_folder / "metadata.jsonl", prompts),
            splits=splits,
            prompt_lengths=lengths,
        )
        torch.save(features, output_path)
        print(f"saved {output_path}: text {tuple(features['text'].shape)}, noise {tuple(pooled_noises.shape)}")


if __name__ == "__main__":
    main()
