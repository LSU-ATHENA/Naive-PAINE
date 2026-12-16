import torch
from torch.nn import functional as F

MAE_WEIGHT = 2
PAIR_WEIGHT = 2


def pairwise_loss(prediction, target):
    """MAE plus a pairwise term, both computed over the last dimension.

    The pairwise term compares the errors of every two items. It is zero when all differences
    between items are correct, even if every prediction is off by the same amount.
    """
    error = prediction - target
    mae = error.abs().mean()

    n = error.shape[-1]
    error_differences = error.unsqueeze(-1) - error.unsqueeze(-2)
    pair = error_differences.abs().sum(dim=(-1, -2)).mean() / (n * (n - 1))

    loss = MAE_WEIGHT * mae + PAIR_WEIGHT * pair
    return loss, mae, pair


def centered_ranks(values):
    """For each item in a row: how many items are smaller minus how many are larger."""
    return (values.unsqueeze(2) - values.unsqueeze(1)).sign().sum(2)


def within_prompt_srcc(prediction, target):
    """Spearman correlation over the noises of each prompt, averaged over prompts. Random is 0."""
    return F.cosine_similarity(centered_ranks(prediction), centered_ranks(target), dim=1).mean().item()


def describe(prediction, target):
    """The numbers written to the training log after every epoch."""
    loss, mae, pair = pairwise_loss(prediction, target)
    return dict(
        loss=loss.item(),
        mae=mae.item(),
        pair=pair.item(),
        pred_mean=prediction.mean().item(),
        pred_std=prediction.std().item(),
        target_mean=target.mean().item(),
        target_std=target.std().item(),
    )


@torch.no_grad()
def evaluate(model, split, scores):
    model.eval()
    prompt_mean, noise_difference = model(split.text, split.noise)
    predicted_scores = prompt_mean[:, None] + noise_difference
    true_mean = scores.mean(1)

    # Score of the image whose noise the predictor ranks first.
    best_noise = noise_difference.argmax(1, keepdim=True)
    chosen_score = scores.gather(1, best_noise).squeeze(1)

    # The same noises scored with the text of another prompt. If this is as good as the real
    # result, the predictor ignores the prompt when it ranks noises.
    other_text = model.prompt_encoder.encode(split.text).roll(1, 0)
    other_difference = model.noise_encoder(other_text, split.noise)

    return dict(
        mean_mae=(prompt_mean - true_mean).abs().mean().item(),
        srcc=within_prompt_srcc(noise_difference, scores),
        srcc_other_prompt=within_prompt_srcc(other_difference, scores),
        gain=(chosen_score - true_mean).mean().item(),
        best_possible_gain=(scores.max(1).values - true_mean).mean().item(),
        image_mae=(predicted_scores - scores).abs().mean().item(),
        image_mae_prompt_only=(prompt_mean[:, None] - scores).abs().mean().item(),
    )
