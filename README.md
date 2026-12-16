# Naïve PAINE: improvement branch

A diffusion model gives a different image for every initial noise, and some noises work better than others.
PAINE predicts how good an image will be **before** it is generated, from the prompt and the initial noise alone.
We can then score 100 noises, keep the best one, and run the diffusion model only once.

This branch contains the predictor that we are currently working on. The code of the paper
([arXiv:2603.12506](https://arxiv.org/abs/2603.12506)) is on the `main` branch.

## How the predictor works

```
predicted score = average score of the prompt + difference made by the noise
```

| Part | Input | What it learns |
|---|---|---|
| Prompt encoder | text vector | the average score of the images of a prompt |
| Noise encoder | noise and encoded text | how much better or worse a noise is than the average noise of that prompt |

**Text vector.** Three vectors are normalized separately and joined:

1. the diffusion model's own text encoder (CLIP end tokens for SDXL and DreamShaper, averaged T5 tokens for
   Hunyuan-DiT and PixArt-Sigma),
2. the text encoder of HPSv2.1,
3. the text encoder of PickScore.

**Noise.** Each 4 × 128 × 128 noise is averaged over a 4 × 4 grid, which leaves 64 numbers.

**Training.** The prompt encoder is trained first. It is then frozen, and the noise encoder is trained on top of it.
Both use the same loss, `2 × MAE + 2 × pairwise`, where the pairwise term compares the errors of every two items.

**Drop token (optional, off by default).** The prompt encoder can also read all tokens of the diffusion model's text
encoder and hide a part of them during training. See [Optional: drop token](#optional-drop-token).

When noises are compared for one prompt, the prompt average is the same for all of them. Only the noise encoder
decides which noise is chosen.

## Files

```
config.py                     diffusion model settings and the list of rewards

model/
  prompt_encoder.py           average score of a prompt
  token_prompt_encoder.py     optional: the same, but reads all tokens
  drop_token.py               optional: three ways to hide a part of the tokens
  noise_encoder.py            noise pooling and the effect of each noise
  paine.py                    the full predictor
  text_vectors.py             the three text vectors

training/
  prepare_features.py         step 1: dataset -> one feature file per diffusion model
  prepare_tokens.py           optional: saves all tokens for drop token
  dataset.py                  loads a feature file
  metrics.py                  loss and evaluation metrics
  train.py                    step 2: trains the predictors
  summarize.py                step 3: table over all seeds

inference/
  diffusion.py                loads the diffusion models and generates images
  noise_selection.py          draws the noises and picks the best one
  generate.py                 one prompt, with and without PAINE
  eval_prompts.py             the 400 evaluation prompts
  scorer.py                   PickScore, HPSv2.1 and ImageReward
  evaluate.py                 best-of-100 evaluation
  summarize.py                evaluation tables

Dataset/                      prompt files for the evaluation
```

## Installation

```bash
git clone -b improvement https://github.com/LSU-ATHENA/Naive-PAINE.git
cd Naive-PAINE
conda create -n paine python=3.10
conda activate paine
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
pip install --no-deps -r requirements.txt
```

`--no-deps` is needed because ImageReward and HPSv2 ask for old versions of some packages.

The `hpsv2` package does not include its vocabulary file. CLIP uses the same file, so copy it from there:

```bash
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
cp "$SITE/clip/bpe_simple_vocab_16e6.txt.gz" "$SITE/hpsv2/src/open_clip/"
```

The diffusion models and reward models are downloaded from Hugging Face on first use.

Run all commands below from the root of the repository.

## Training

### Dataset

The dataset has 5,000 prompts (4,000 train, 500 validation, 500 test). Every diffusion model generated 20 images per
prompt, and every image was scored by the three reward models. It is not part of this repository. The code expects:

```
<dataset>/
  hpm_prompts_5k/
    prompts_5k.json           list of {"prompt": ...}, ordered by prompt id
    splits.json               train_prompt_ids, val_prompt_ids, test_prompt_ids
  hpm/<dm>/
    metadata.jsonl            one line per image: prompt_id, sample_idx, prompt, noise_seed,
                              pick_score, hpsv2, image_reward
    embeds/p0000.pt ...       text encoder output of the diffusion model, one file per prompt
```

`<dm>` is `sdxl`, `dreamshaper`, `hunyuan_dit` or `pixart_sigma`. The images and noises are not needed. The noises are
drawn again from their seeds.

### Step 1: prepare the features

```bash
python -m training.prepare_features --dataset <dataset> --out features
```

### Step 2: train

```bash
python -m training.train --dm sdxl --features features --out results
```

This trains one predictor for each of the three rewards and five seeds (42 to 46). Use `--rewards` and `--seeds` to
train fewer. Finished runs are skipped, so the same command can be used to continue.

Every run writes to `results/<dm>/<reward>/seed<seed>/`:

| File | Content |
|---|---|
| `best.pt` | weights from the best validation epoch, and the settings |
| `history.json` | train and validation numbers of every epoch, starting with the untrained model |
| `result.json` | final validation and test results |

### Step 3: collect the results

```bash
python -m training.summarize --results results
```

| Metric | Meaning | Better |
|---|---|---|
| `mean_mae` | error of the predicted prompt average | lower |
| `srcc` | rank correlation between predicted and real scores over the 20 noises of a prompt (random = 0) | higher |
| `srcc_other_prompt` | the same, but with the text of another prompt | compare with `srcc` |
| `gain` | score of the chosen image minus the prompt average | higher |
| `best_possible_gain` | `gain` of a perfect predictor | upper limit |
| `image_mae` | error of the predicted score of each image | lower |
| `image_mae_prompt_only` | the same error without the noise encoder | compare with `image_mae` |

HPSv2 scores are multiplied by 100.

### Optional: drop token

Save all tokens once. This needs the feature files from step 1.

```bash
python -m training.prepare_tokens --dataset <dataset> --out features --dms sdxl
```

Then change `TOKEN_SETTINGS` in `config.py` and train into a new folder:

```python
TOKEN_SETTINGS = dict(drop_mode="token", drop_rate=0.3)
```

```bash
python -m training.train --dm sdxl --features features --out results_drop_token
```

| `drop_mode` | What is hidden during training |
|---|---|
| `None` | nothing, all tokens are used |
| `"token"` | whole tokens, the same ones for both text encoders of SDXL and DreamShaper |
| `"encoder"` | whole tokens, chosen separately for each text encoder |
| `"element"` | single numbers inside the token vectors |

Only the diffusion model's tokens are hidden, never the HPSv2.1 and PickScore vectors. Hunyuan-DiT and PixArt-Sigma
use one text encoder here, so `"token"` and `"encoder"` are the same for them. Predictors trained this way can be
compared with `training.summarize`, but they cannot be used for image generation yet.

## Inference

### One prompt

```bash
python -m inference.generate \
    --dm sdxl \
    --reward pick_score \
    --checkpoint results/sdxl/pick_score/seed42/best.pt \
    --prompt "A curious cat exploring a haunted mansion"
```

This saves two images in `samples/`: `standard.png` uses the first noise, and `paine.png` uses the best of 100 noises
according to the predictor.

### Evaluation on 400 prompts

The evaluation uses the first 100 prompts of Pick-a-Pic, all 200 prompts of DrawBench and the first 100 prompts of
HPDv2. For each prompt it picks a noise with each of the three predictors, generates the images, and scores them with
all three reward models.

```bash
python -m inference.evaluate --dm sdxl --results results --seed 42 --out evaluation
python -m inference.summarize --evaluation evaluation
```

Add `--limit 3` for a quick test. To use several GPUs, start one process per GPU with the same `--num_shards` and a
different `--shard`, for example `--num_shards 2 --shard 0` and `--num_shards 2 --shard 1`. Finished prompts are
skipped when the command is started again.

## License

MIT, see [LICENSE](LICENSE).
