"""Generates one prompt twice: with the first noise, and with the noise that PAINE chose."""
import argparse
from pathlib import Path

import torch

from config import DIFFUSION_MODELS, REWARDS
from inference.diffusion import generate_image, load_pipeline
from inference.noise_selection import choose_noise, draw_noises, get_predictor_text, load_predictor
from model.text_vectors import HPSTextEncoder, PickScoreTextEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--dm", choices=list(DIFFUSION_MODELS), required=True)
    parser.add_argument("--reward", choices=REWARDS, default="pick_score")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("samples"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    pipe = load_pipeline(args.dm, device)
    predictor = load_predictor(args.checkpoint, args.dm, args.reward, device)

    text = get_predictor_text(pipe, args.dm, args.prompt, HPSTextEncoder(device), PickScoreTextEncoder(device))
    noises = draw_noises(args.noise_seed)
    chosen = choose_noise(predictor, text, noises)
    print(f"chosen noise: {chosen} of {len(noises)}")

    generate_image(pipe, args.dm, args.prompt, noises[0]).save(args.out / "standard.png")
    generate_image(pipe, args.dm, args.prompt, noises[chosen]).save(args.out / "paine.png")
    print(f"saved standard.png and paine.png in {args.out}")


if __name__ == "__main__":
    main()
