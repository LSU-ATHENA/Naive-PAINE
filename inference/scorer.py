import hpsv2
import ImageReward
import torch


class Scorer:
    """Scores generated images with the same three reward models that made the training labels."""

    def __init__(self, pick_encoder, device):
        # The PickScore model is already loaded for its text encoder.
        self.pick_model = pick_encoder.model
        self.pick_processor = pick_encoder.processor
        self.image_reward = ImageReward.load("ImageReward-v1.0", device=device)
        self.device = device

    @torch.no_grad()
    def score(self, prompt, images):
        """Returns one dictionary of scores per image."""
        inputs = self.pick_processor(
            images=images, text=prompt, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        pick_scores = self.pick_model(**inputs).logits_per_image[:, 0].tolist()
        hps_scores = hpsv2.score(images, prompt, hps_version="v2.1")

        results = []
        for image, pick_score, hps_score in zip(images, pick_scores, hps_scores):
            results.append(dict(
                pick_score=pick_score,
                hpsv2=float(hps_score) * 100,
                image_reward=self.image_reward.score(prompt, image),
            ))
        return results
