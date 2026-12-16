"""Prints one table with the mean and standard deviation over seeds."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from config import DIFFUSION_MODELS, REWARDS

COLUMNS = [
    ("val", "mean_mae"),
    ("test", "mean_mae"),
    ("val", "srcc"),
    ("test", "srcc"),
    ("test", "srcc_other_prompt"),
    ("test", "gain"),
    ("test", "best_possible_gain"),
    ("test", "image_mae"),
    ("test", "image_mae_prompt_only"),
]


def format_mean_and_std(values):
    std = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.3f} ± {std:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    header = ["model", "reward", "seeds"] + [f"{split} {metric}" for split, metric in COLUMNS]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))

    for dm in DIFFUSION_MODELS:
        for reward in REWARDS:
            paths = sorted((args.results / dm / reward).glob("seed*/result.json"))
            if not paths:
                continue
            results = [json.loads(path.read_text()) for path in paths]
            cells = [dm, reward, str(len(results))]
            for split, metric in COLUMNS:
                cells.append(format_mean_and_std([result[split][metric] for result in results]))
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
