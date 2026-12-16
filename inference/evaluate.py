"""Best-of-100 evaluation: compares the noise chosen by PAINE with the first noise on 400 prompts."""
import argparse
import json
import time
from pathlib import Path

import torch

from config import DIFFUSION_MODELS, REWARDS
from inference.diffusion import generate_image, load_pipeline
from inference.eval_prompts import FIRST_NOISE_SEED, load_eval_prompts
from inference.noise_selection import choose_noise, draw_noises, get_predictor_text, load_predictor
from inference.scorer import Scorer
from model.text_vectors import HPSTextEncoder, PickScoreTextEncoder


def save_json(path, data):
    # Writing to a temporary file first means that a stopped job never leaves a half-written result.
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(data, indent=2))
    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dm", choices=list(DIFFUSION_MODELS), required=True)
    parser.add_argument("--results", type=Path, default=Path("results"), help="output folder of training")
    parser.add_argument("--seed", type=int, default=42, help="training seed of the predictors")
    parser.add_argument("--out", type=Path, default=Path("evaluation"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1, help="split the prompts over several GPUs")
    parser.add_argument("--limit", type=int, default=None, help="number of prompts, for a quick test")
    args = parser.parse_args()

    prompts = load_eval_prompts(Path("Dataset"))
    prompts = prompts[args.shard::args.num_shards][:args.limit]
    folder = args.out / args.dm
    (folder / "images").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    pipe = load_pipeline(args.dm, device)
    hps_encoder = HPSTextEncoder(device)
    pick_encoder = PickScoreTextEncoder(device)
    scorer = Scorer(pick_encoder, device)

    predictors = {}
    for reward in REWARDS:
        checkpoint_path = args.results / args.dm / reward / f"seed{args.seed}" / "best.pt"
        predictors[reward] = load_predictor(checkpoint_path, args.dm, reward, device)

    for count, (prompt_set, row_number, prompt) in enumerate(prompts, start=1):
        name = f"{prompt_set}_{row_number:04d}"
        result_path = folder / f"{name}.json"
        if result_path.exists():
            continue
        start_time = time.time()

        noise_seed = FIRST_NOISE_SEED[prompt_set] + row_number
        noises = draw_noises(noise_seed)
        text = get_predictor_text(pipe, args.dm, prompt, hps_encoder, pick_encoder)
        picks = {reward: choose_noise(predictor, text, noises) for reward, predictor in predictors.items()}

        # Predictors often agree, so each chosen noise is generated only once. Noise 0 is the baseline.
        candidates = sorted({0, *picks.values()})
        images = []
        for candidate in candidates:
            image = generate_image(pipe, args.dm, prompt, noises[candidate])
            image.save(folder / "images" / f"{name}_c{candidate:02d}.png")
            images.append(image)
        scores = dict(zip(candidates, scorer.score(prompt, images)))

        save_json(result_path, dict(
            dm=args.dm,
            prompt_set=prompt_set,
            row=row_number,
            prompt=prompt,
            noise_seed=noise_seed,
            picks=picks,
            scores=scores,
        ))
        print(f"[{count}/{len(prompts)}] {name} picks {picks} ({time.time() - start_time:.0f}s)")


if __name__ == "__main__":
    main()
