import csv

# Every prompt gets its own 100 noises. Its seed is the first seed of the set plus its row number.
# All of them are far below the training seeds, which start at 1,000,000.
FIRST_NOISE_SEED = {"pickapic": 0, "drawbench": 10_000, "hpdv2": 20_000}


def read_pickapic(path):
    """The first 100 prompts. Row 87 of the file is empty, so they end at row 100."""
    prompts = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row_number, row in enumerate(csv.DictReader(file)):
            prompt = row["caption"].strip()
            if prompt:
                prompts.append(("pickapic", row_number, prompt))
    return prompts[:100]


def read_drawbench(path):
    """All 200 prompts."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [("drawbench", i, row["Prompts"].strip()) for i, row in enumerate(csv.DictReader(file))]


def read_hpdv2(path):
    """The first 100 prompts. They contain commas without quotes, so a csv reader would cut them off."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    prompts = []
    for row_number, line in enumerate(lines[1:101]):
        _, prompt = line.split(",", 1)
        prompts.append(("hpdv2", row_number, prompt.strip()))
    return prompts


def load_eval_prompts(folder):
    """Returns a list of (prompt set, row number, prompt)."""
    prompts = (
        read_pickapic(folder / "pickscore.csv")
        + read_drawbench(folder / "drawbench.csv")
        + read_hpdv2(folder / "HPD_prompt.csv")
    )
    if len(prompts) != 400:
        raise ValueError(f"Expected 400 prompts in {folder}, found {len(prompts)}")
    return prompts
