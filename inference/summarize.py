"""Prints the evaluation tables. Every cell shows the mean score and the difference from the first noise."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from config import DIFFUSION_MODELS, REWARDS

EXPECTED_PROMPTS = {"pickapic": 100, "drawbench": 200, "hpdv2": 100, "all": 400}


def format_comparison(chosen_scores, standard_scores):
    """Both lists hold the same prompts in the same order, so the difference is taken per prompt."""
    differences = [chosen - standard for chosen, standard in zip(chosen_scores, standard_scores)]
    standard_error = stdev(differences) / sqrt(len(differences))
    star = "*" if abs(mean(differences)) > 2 * standard_error else ""
    return f"{mean(chosen_scores):.3f} ({mean(differences):+.3f} ± {standard_error:.3f}){star}"


def print_table(results):
    print("| noise chosen by | " + " | ".join(REWARDS) + " |")
    print("|" + "---|" * (len(REWARDS) + 1))

    # JSON turns the candidate numbers into strings. "0" is the first noise.
    standard_scores = {metric: [r["scores"]["0"][metric] for r in results] for metric in REWARDS}
    print("| first noise | " + " | ".join(f"{mean(standard_scores[metric]):.3f}" for metric in REWARDS) + " |")

    for target in REWARDS:
        cells = []
        for metric in REWARDS:
            chosen_scores = [r["scores"][str(r["picks"][target])][metric] for r in results]
            cells.append(format_comparison(chosen_scores, standard_scores[metric]))
        print(f"| PAINE ({target}) | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, default=Path("evaluation"))
    args = parser.parse_args()

    print("± is the standard error. * marks a difference larger than two standard errors.")
    for dm in DIFFUSION_MODELS:
        all_results = [json.loads(path.read_text()) for path in sorted((args.evaluation / dm).glob("*.json"))]
        for prompt_set, expected in EXPECTED_PROMPTS.items():
            results = [r for r in all_results if prompt_set in ("all", r["prompt_set"])]
            if len(results) < 2:
                continue
            note = "" if len(results) == expected else f" (incomplete, expected {expected})"
            print(f"\n### {dm}, {prompt_set}: {len(results)} prompts{note}\n")
            print_table(results)


if __name__ == "__main__":
    main()
