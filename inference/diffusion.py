import diffusers
import torch

from config import DIFFUSION_MODELS
from model.text_vectors import clip_end_positions, clip_text_vector, t5_text_vector


def load_pipeline(dm, device):
    settings = DIFFUSION_MODELS[dm]
    pipeline_class = getattr(diffusers, settings["pipeline"])
    pipe = pipeline_class.from_pretrained(settings["repo"], torch_dtype=torch.float16)
    if settings["use_dpm_solver"]:
        pipe.scheduler = diffusers.DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def generate_image(pipe, dm, prompt, noise):
    settings = DIFFUSION_MODELS[dm]
    extra_arguments = {}
    if dm == "pixart_sigma":
        # PixArt-Sigma rewrites the prompt by default. The training images used the original text.
        extra_arguments["clean_caption"] = False

    result = pipe(
        prompt=prompt,
        latents=noise[None].to(pipe.device),
        num_inference_steps=settings["steps"],
        guidance_scale=settings["guidance"],
        **extra_arguments,
    )
    return result.images[0].convert("RGB")


@torch.no_grad()
def diffusion_text_vector(pipe, dm, prompt):
    """The diffusion model's own text vector, computed in the same way as for training."""
    if DIFFUSION_MODELS[dm]["text_encoder"] == "clip":
        token_embeddings = pipe.encode_prompt(prompt, device=pipe.device)[0]
        end_positions = clip_end_positions(prompt, [pipe.tokenizer, pipe.tokenizer_2])
        return clip_text_vector(token_embeddings[0], end_positions)

    if dm == "hunyuan_dit":
        # text_encoder_index=1 selects the T5 encoder.
        token_embeddings, _, attention_mask, _ = pipe.encode_prompt(
            prompt, device=pipe.device, dtype=pipe.transformer.dtype, max_sequence_length=256, text_encoder_index=1
        )
    else:
        token_embeddings, attention_mask, _, _ = pipe.encode_prompt(
            prompt, device=pipe.device, clean_caption=False, max_sequence_length=300
        )
    return t5_text_vector(token_embeddings[0], attention_mask[0])
