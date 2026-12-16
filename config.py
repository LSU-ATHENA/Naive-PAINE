# Generation settings of each diffusion model. The training images were made with the same settings,
# so a predictor only matches its diffusion model as long as these stay unchanged.
DIFFUSION_MODELS = {
    "sdxl": dict(
        repo="stabilityai/stable-diffusion-xl-base-1.0",
        pipeline="StableDiffusionXLPipeline",
        text_encoder="clip",
        steps=50,
        guidance=5.5,
        use_dpm_solver=True,
    ),
    "dreamshaper": dict(
        repo="Lykon/dreamshaper-xl-v2-turbo",
        pipeline="StableDiffusionXLPipeline",
        text_encoder="clip",
        steps=50,
        guidance=3.5,
        use_dpm_solver=True,
    ),
    "hunyuan_dit": dict(
        repo="Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers",
        pipeline="HunyuanDiTPipeline",
        text_encoder="t5",
        steps=50,
        guidance=5.0,
        use_dpm_solver=True,
    ),
    "pixart_sigma": dict(
        repo="PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        pipeline="PixArtSigmaPipeline",
        text_encoder="t5",
        steps=20,
        guidance=4.5,
        use_dpm_solver=False,
    ),
}

# A separate predictor is trained for each reward. HPSv2 is multiplied by 100 everywhere.
REWARDS = ["pick_score", "hpsv2", "image_reward"]

# Shape of one initial noise for a 1024x1024 image. It is the same for all four diffusion models.
NOISE_SHAPE = (4, 128, 128)

# None: the predictor reads one summary vector per prompt. This is the version we use.
# To read all tokens instead, with or without drop token, use for example:
#     TOKEN_SETTINGS = dict(drop_mode="token", drop_rate=0.3)
# drop_mode is None, "token", "encoder" or "element". See model/token_prompt_encoder.py.
TOKEN_SETTINGS = None
