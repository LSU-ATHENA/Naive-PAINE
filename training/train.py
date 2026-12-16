import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

import torch

from config import DIFFUSION_MODELS, REWARDS, TOKEN_SETTINGS
from model.paine import PAINE
from training.dataset import load_splits, use_all_tokens
from training.metrics import MAE_WEIGHT, PAIR_WEIGHT, describe, evaluate, pairwise_loss, within_prompt_srcc

PROMPT_SETTINGS = dict(epochs=100, updates_per_epoch=8, lr=3e-4, weight_decay=0.01)
NOISE_SETTINGS = dict(epochs=40, prompts_per_batch=400, lr=1e-3, weight_decay=0.01)


def make_optimizer(module, settings):
    optimizer = torch.optim.AdamW(module.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    return optimizer, scheduler


def update(optimizer, prediction, target):
    loss, _, _ = pairwise_loss(prediction, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def train_prompt_encoder(model, splits, prompt_means):
    """Stage 1: learn the average score of each prompt. Keeps the epoch with the lowest validation MAE."""
    encoder = model.prompt_encoder
    train_text = splits["train"].text
    train_target = (prompt_means["train"] - model.mean_center) / model.mean_scale
    optimizer, scheduler = make_optimizer(encoder, PROMPT_SETTINGS)

    history = []
    best_mae = float("inf")
    # Epoch 0 only evaluates the untrained model, as a starting point for the log.
    for epoch in range(PROMPT_SETTINGS["epochs"] + 1):
        if epoch > 0:
            encoder.train()
            # Every update uses all training prompts, so the pairwise loss compares all of them.
            for _ in range(PROMPT_SETTINGS["updates_per_epoch"]):
                update(optimizer, encoder(train_text), train_target)
            scheduler.step()

        encoder.eval()
        log = dict(epoch=epoch)
        with torch.no_grad():
            for name in ("train", "val"):
                prediction = encoder(splits[name].text) * model.mean_scale + model.mean_center
                log[name] = describe(prediction, prompt_means[name])
        history.append(log)
        print(f"prompt {epoch:3d} | MAE train {log['train']['mae']:.4f} val {log['val']['mae']:.4f} | "
              f"pred std {log['val']['pred_std']:.3f} target std {log['val']['target_std']:.3f}")

        if log["val"]["mae"] < best_mae:
            best_mae = log["val"]["mae"]
            best_epoch = epoch
            best_weights = copy.deepcopy(encoder.state_dict())

    encoder.load_state_dict(best_weights)
    return history, best_epoch


def train_noise_encoder(model, splits, noise_differences):
    """Stage 2: learn how far each noise is from its prompt average. Keeps the epoch with the highest
    validation SRCC. The prompt encoder stays fixed, so its output is computed only once."""
    encoder = model.noise_encoder
    with torch.no_grad():
        encoded_text = {name: model.prompt_encoder.encode(splits[name].text) for name in ("train", "val")}

    train_noise = splits["train"].noise
    train_target = noise_differences["train"] / model.noise_scale
    optimizer, scheduler = make_optimizer(encoder, NOISE_SETTINGS)

    history = []
    best_srcc = float("-inf")
    for epoch in range(NOISE_SETTINGS["epochs"] + 1):
        if epoch > 0:
            encoder.train()
            shuffled = torch.randperm(len(train_noise), device=train_noise.device)
            for batch in shuffled.split(NOISE_SETTINGS["prompts_per_batch"]):
                prediction = encoder(encoded_text["train"][batch], train_noise[batch])
                update(optimizer, prediction, train_target[batch])
            scheduler.step()

        encoder.eval()
        log = dict(epoch=epoch)
        with torch.no_grad():
            for name in ("train", "val"):
                prediction = encoder(encoded_text[name], splits[name].noise) * model.noise_scale
                log[name] = describe(prediction, noise_differences[name])
                log[name]["srcc"] = within_prompt_srcc(prediction, noise_differences[name])
        history.append(log)
        print(f"noise  {epoch:3d} | SRCC train {log['train']['srcc']:.4f} val {log['val']['srcc']:.4f} | "
              f"MAE train {log['train']['mae']:.4f} val {log['val']['mae']:.4f} | "
              f"pred std {log['val']['pred_std']:.3f} target std {log['val']['target_std']:.3f}")

        if log["val"]["srcc"] > best_srcc:
            best_srcc = log["val"]["srcc"]
            best_epoch = epoch
            best_weights = copy.deepcopy(encoder.state_dict())

    encoder.load_state_dict(best_weights)
    return history, best_epoch


def train_predictor(splits, text_dim, token_dims, dm, reward, seed, folder):
    """Trains the predictor of one diffusion model and one reward, then saves it with its results."""
    scores, prompt_means, noise_differences = {}, {}, {}
    for name, split in splits.items():
        scores[name] = split.scores[:, :, REWARDS.index(reward)]
        prompt_means[name] = scores[name].mean(1)
        noise_differences[name] = scores[name] - scores[name].mean(1, keepdim=True)
        print(f"{name}: {len(scores[name])} prompts, mean {prompt_means[name].mean():.3f}, "
              f"std between prompts {prompt_means[name].std():.3f}, "
              f"std within a prompt {noise_differences[name].std():.3f}")

    torch.manual_seed(seed)
    model = PAINE(text_dim, token_dims, TOKEN_SETTINGS).to(splits["train"].scores.device)
    model.mean_center.copy_(prompt_means["train"].mean())
    model.mean_scale.copy_(prompt_means["train"].std())
    model.noise_scale.copy_(noise_differences["train"].std())

    prompt_history, prompt_epoch = train_prompt_encoder(model, splits, prompt_means)
    # Seeding again makes stage 2 independent of how many random numbers stage 1 used.
    torch.manual_seed(seed)
    noise_history, noise_epoch = train_noise_encoder(model, splits, noise_differences)

    config = dict(
        dm=dm,
        reward=reward,
        seed=seed,
        text_dim=text_dim,
        token_dims=token_dims,
        token_settings=TOKEN_SETTINGS,
        prompt=PROMPT_SETTINGS,
        noise=NOISE_SETTINGS,
        mae_weight=MAE_WEIGHT,
        pair_weight=PAIR_WEIGHT,
        timestamp=datetime.now().isoformat(timespec="seconds"),
    )
    result = dict(
        config=config,
        prompt_epoch=prompt_epoch,
        noise_epoch=noise_epoch,
        val=evaluate(model, splits["val"], scores["val"]),
        test=evaluate(model, splits["test"], scores["test"]),
    )

    folder.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), config=config), folder / "best.pt")
    (folder / "history.json").write_text(json.dumps(dict(prompt=prompt_history, noise=noise_history)))
    (folder / "result.json").write_text(json.dumps(result, indent=2))

    for name in ("val", "test"):
        rounded = {metric: round(value, 4) for metric, value in result[name].items()}
        print(f"{dm} {reward} seed {seed} {name}: {rounded}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dm", choices=list(DIFFUSION_MODELS), required=True)
    parser.add_argument("--rewards", nargs="+", choices=REWARDS, default=REWARDS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features_path = args.features / f"{args.dm}.pt"
    splits = load_splits(features_path, device)
    text_dim = splits["train"].text.shape[1]
    token_dims = None
    if TOKEN_SETTINGS is not None:
        token_dims = use_all_tokens(splits, features_path, device)
    print(f"text_dim {text_dim}, token settings {TOKEN_SETTINGS}")

    for reward in args.rewards:
        for seed in args.seeds:
            folder = args.out / args.dm / reward / f"seed{seed}"
            if (folder / "result.json").exists():
                print(f"{folder} is already finished, skipped")
                continue
            train_predictor(splits, text_dim, token_dims, args.dm, reward, seed, folder)


if __name__ == "__main__":
    main()
