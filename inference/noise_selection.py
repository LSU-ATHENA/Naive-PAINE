import torch

from config import NOISE_SHAPE
from inference.diffusion import diffusion_text_vector
from model.noise_encoder import pool_noise
from model.paine import PAINE
from model.text_vectors import combine_text_vectors

NUM_CANDIDATES = 100


def draw_noises(seed):
    """Candidate noises for one prompt. Candidate 0 is the noise used without PAINE."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((NUM_CANDIDATES, *NOISE_SHAPE), generator=generator).half()


def load_predictor(checkpoint_path, dm, reward, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["dm"] != dm or config["reward"] != reward:
        raise ValueError(f"{checkpoint_path} was trained for {config['dm']} and {config['reward']}")

    if config.get("token_settings") is not None:
        raise ValueError(f"{checkpoint_path} reads all tokens. Image generation only supports the text vector.")

    predictor = PAINE(config["text_dim"])
    predictor.load_state_dict(checkpoint["model"])
    return predictor.eval().to(device)


def get_predictor_text(pipe, dm, prompt, hps_encoder, pick_encoder):
    """The text input of the predictor for one prompt: (1, text_dim)."""
    diffusion_vector = diffusion_text_vector(pipe, dm, prompt)[None]
    return combine_text_vectors(diffusion_vector, hps_encoder.encode([prompt]), pick_encoder.encode([prompt]))


@torch.no_grad()
def choose_noise(predictor, text, noises):
    """Returns the index of the noise with the highest predicted score.

    All candidates share one prompt, so only the noise part of the prediction matters here.
    """
    pooled_noises = pool_noise(noises)[None].to(text.device)
    _, noise_difference = predictor(text, pooled_noises)
    return noise_difference[0].argmax().item()
