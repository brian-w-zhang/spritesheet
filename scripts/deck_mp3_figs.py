"""Sprite figures for the MP3 deck (round 3), read from the generation bank (the same pixels the sheet draws).

  uv run python scripts/deck_mp3_figs.py          → docs/slides/mp3/img/{progress,gens,seeds3,range,blind_row,crit_*}.png + figs.json

Seeds are chosen per prompt so Mosaic 7 is good, then every generation is shown at that same seed (no per-model picking).
The "every seed" figure shows all 8 seeds of every generation. figs.json records every prompt/seed/model used.
"""
import glob, gzip, json, os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANK = os.path.join(ROOT, "tools", "bank-site", "public", "data")
OUT = os.path.join(ROOT, "docs", "slides", "mp3", "img")
meta = json.load(open(os.path.join(BANK, "meta.json")))
idx = {p["prompt"]: i for i, p in enumerate(meta["prompts"])}
GEN = ["v1", "v2", "v3", "v4s", "v4skd256", "v4skd256m", "v4skd256mtl"]   # Mosaic 1..7 (D-64)
CELL = 96
_c = {}


def sprite(model, prompt, seed):
    m = meta["models"][model]; n = m["n"]
    if model not in _c:
        _c[model] = np.frombuffer(gzip.open(os.path.join(BANK, f"sprites_{model}.gz")).read(), np.uint8).reshape(-1, n, n)
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in m["palette"]], np.uint8)
    a = pal[_c[model][idx[prompt] * 8 + seed - 1]]
    k = CELL // n   # Mosaic 1-2 drew 32x32 (x3), the rest 24x24 (x4): every sprite fills the same 96 px cell exactly
    return np.kron(a, np.ones((k, k, 1), np.uint8))


def tile(rows, gap=2, rgap=None):
    """rows: list of lists of 24x24x3 arrays (None = blank). gap/rgap in source pixels (scaled with the image)."""
    rgap = gap if rgap is None else rgap
    C = CELL; gap *= 4; rgap *= 4
    h = len(rows) * C + (len(rows) - 1) * rgap; w = max(len(r) for r in rows) * C + (max(len(r) for r in rows) - 1) * gap
    im = np.full((h, w, 3), 255, np.uint8)
    for r, row in enumerate(rows):
        for c, a in enumerate(row):
            if a is not None:
                im[r * (C + rgap):r * (C + rgap) + C, c * (C + gap):c * (C + gap) + C] = a
    return im


def save(name, arr, scale=None):   # arrays are already at 96 px per sprite; the slide sets the display size
    Image.fromarray(arr).save(os.path.join(OUT, name))


figs = {}
# 1 · progress: columns = prompts, rows = Mosaic 1..7, one seed per prompt (chosen so Mosaic 7 is good)
PROG = [("anchor", 1), ("jellyfish", 4), ("wagon wheel", 2), ("lamp", 3), ("torch", 6), ("beetle", 5), ("ice cube", 2), ("crystal", 4)]
save("progress.png", tile([[sprite(g, p, s) for p, s in PROG] for g in GEN], gap=3, rgap=3), 4)
figs["progress"] = {"prompts": PROG, "rows": GEN}

# 2 · generation cards: one prompt through all seven generations
GENP = ("rainbow", 1)
for k, g in enumerate(GEN):
    save(f"gen_{k + 1}.png", sprite(g, *GENP), 6)
figs["gens"] = {"prompt": GENP, "rows": GEN}

# 3 · every seed: three prompts, every generation, all 8 seeds
SEEDP = ["frog", "maple leaf", "anvil"]
for p in SEEDP:
    save(f"seeds_{p.replace(' ', '-')}.png", tile([[sprite(g, p, s) for s in range(1, 9)] for g in GEN], gap=2, rgap=3), 3)
figs["seeds"] = {"prompts": SEEDP, "seeds": list(range(1, 9)), "rows": GEN}

# 4 · range: Mosaic 7, 24 prompts x seeds 1-4 (prompts chosen by eye, seeds not picked), each prompt a 2x2 block
RANGE = ["fire", "heart", "apple", "blue slime", "candle", "tree stump", "fern frond", "acorn", "pouch", "wooden crate",
         "cart wheel", "copper coin", "crystal shard", "barrel", "fence", "brick", "flare", "water drop", "rope coil",
         "crystal geode", "golden crown", "moth", "flesh golem", "wraith"]
BG8, BH = 8, 50   # gap inside a block, gap between rows of blocks (room for the label); px at 96 per sprite
blk = 2 * CELL + BG8
W, Hh = 6 * blk + 5 * 40, 4 * blk + 3 * BH
im = np.full((Hh, W, 3), 255, np.uint8)
for k, p in enumerate(RANGE):
    x0, y0 = (k % 6) * (blk + 40), (k // 6) * (blk + BH)
    for s in range(4):
        x, y = x0 + (s % 2) * (CELL + BG8), y0 + (s // 2) * (CELL + BG8)
        im[y:y + CELL, x:x + CELL] = sprite("v4skd256mtl", p, s + 1)
save("range.png", im)
figs["range"] = {"model": "v4skd256mtl", "prompts": RANGE, "seeds": [1, 2, 3, 4], "layout": "6 x 4 blocks of 2x2 seeds"}

# 5 · blind review row: the real blocks for one base3 row, in the reviewers' A/B/C order, with their real counts
B3 = os.path.join(ROOT, "artifacts", "bank", "blind", "base3")
key = json.load(open(os.path.join(B3, "key.json")))["key"]
rev = {r["i"]: r for f in glob.glob(os.path.join(B3, "review_*.json")) for r in json.load(open(f))}
sheets = json.load(open(os.path.join(B3, "sheets.json")))
pr = {x["i"]: x["prompt"] for v in sheets.values() for x in v}
I = next(i for i, p in pr.items() if p == "porcelain doll")
blocks = []
for L in "ABC":
    m = key[str(I)][L]
    blocks.append({"letter": L, "model": m, "rec": rev[I][L]["rec"]})
    save(f"blind_{L}.png", tile([[sprite(m, pr[I], s) for s in range(1, 9)]], gap=2), 3)
figs["blind"] = {"prompt": pr[I], "i": I, "blocks": blocks, "best": rev[I]["best"], "source": "artifacts/bank/blind/base3"}

# 6 · critique evidence: all 8 seeds, MP2 model vs Mosaic 7
CRIT = "treasure chest"
save("crit_seeds.png", tile([[sprite(g, CRIT, s) for s in range(1, 9)] for g in ("v3", "v4skd256mtl")], gap=2, rgap=4), 3)
figs["crit"] = {"prompt": CRIT, "rows": ["v3", "v4skd256mtl"]}

# 7 · vision-judge illustration: one Mosaic 7 sprite as the judge sees it (no prompt)
save("vlm_example.png", sprite("v4skd256mtl", "key", 4))
figs["vlm_example"] = {"model": "v4skd256mtl", "prompt": "key", "seed": 4}

# 8 · a caught claim (AI slide): "tiny" before and after size augmentation reached the student, seeds 1-4
TINY = ["tiny heart", "tiny chest"]
for g, nm in (("v4skd256m", "tiny_m6.png"), ("v4skd256mtl", "tiny_m7.png")):
    save(nm, tile([[sprite(g, p, sd) for p in TINY for sd in range(1, 5)]], gap=2))
figs["tiny"] = {"prompts": TINY, "seeds": [1, 2, 3, 4], "rows": ["v4skd256m", "v4skd256mtl"]}

json.dump(figs, open(os.path.join(OUT, "figs.json"), "w"), indent=1)
print(json.dumps(figs["blind"]))
