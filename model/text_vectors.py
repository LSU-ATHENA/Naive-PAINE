"""The predictor reads three text vectors: one from the diffusion model, one from HPSv2.1 and one from PickScore."""
import torch
from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
from huggingface_hub import hf_hub_download
from torch.nn import functional as F
from transformers import AutoModel, AutoProcessor

CLIP_L_DIM = 768


def clip_end_positions(prompt, tokenizers):
    """Position of the end token in each of the two CLIP encoders of SDXL."""
    positions = []
    for tokenizer in tokenizers:
        token_ids = tokenizer(prompt, max_length=77, truncation=True).input_ids
        positions.append(len(token_ids) - 1)
    return positions


def clip_text_vector(token_embeddings, end_positions):
    """SDXL and DreamShaper: the end tokens of both CLIP encoders, (77, 2048) -> (2048,).

    SDXL stores the two encoders side by side: the first 768 numbers of each token are from
    CLIP-L and the other 1280 are from CLIP-bigG.
    """
    end_l, end_g = end_positions
    clip_l = token_embeddings[end_l, :CLIP_L_DIM]
    clip_g = token_embeddings[end_g, CLIP_L_DIM:]
    return torch.cat([clip_l, clip_g]).float()


def t5_text_vector(token_embeddings, attention_mask):
    """Hunyuan-DiT and PixArt-Sigma: T5 has no summary token, so the real tokens are averaged."""
    real_tokens = token_embeddings[attention_mask.bool()]
    return real_tokens.float().mean(0)


def combine_text_vectors(diffusion_vectors, hps_vectors, pick_vectors):
    """Normalizes each vector on its own, so that none of the three dominates, and joins them."""
    normalized = [F.layer_norm(v, v.shape[-1:]) for v in (diffusion_vectors, hps_vectors, pick_vectors)]
    return torch.cat(normalized, dim=-1)


class HPSTextEncoder:

    def __init__(self, device):
        self.device = device
        self.tokenizer = get_tokenizer("ViT-H-14")
        self.model, _, _ = create_model_and_transforms(
            "ViT-H-14", pretrained=None, device="cpu", precision="amp", output_dict=True
        )
        checkpoint_path = hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval().to(device)

    @torch.no_grad()
    def encode(self, prompts):
        token_ids = self.tokenizer(prompts).to(self.device)
        with torch.autocast(self.device.type):
            vectors = self.model.encode_text(token_ids)
        return F.normalize(vectors.float(), dim=-1)


class PickScoreTextEncoder:

    def __init__(self, device):
        self.device = device
        self.processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
        self.model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device)

    @torch.no_grad()
    def encode(self, prompts):
        inputs = self.processor(
            text=prompts, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        vectors = self.model.get_text_features(**inputs)
        return F.normalize(vectors.float(), dim=-1)
