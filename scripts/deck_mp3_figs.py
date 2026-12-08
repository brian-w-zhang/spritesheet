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
GENP = ("red potion", 1)
for k, g in enumerate(GEN):
    save(f"gen_{k + 1}.png", sprite(g, *GENP), 6)
figs["gens"] = {"prompt": GENP, "rows": GEN}

# 3+4 · gallery (one slide): history grid, unseen word pairs, and a Mosaic 7 wall. Labels are burned in at 2x.
from PIL import ImageDraw, ImageFont
FT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 21)
FTB = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)


def labelled(cells, cols, colw, rowh, top=0, left=0, labels=None, under=None):
    """cells: list of (row, col, array96). labels: {col: text} drawn above (wrapped to 2 lines); under: {(row,col): text}."""
    rows = max(r for r, _, _ in cells) + 1
    W = left + cols * colw; Hh = top + rows * rowh
    im = Image.new("RGB", (W, Hh), "white"); d = ImageDraw.Draw(im)
    for r, c, a in cells:
        im.paste(Image.fromarray(a), (left + c * colw, top + r * rowh))
    for c, t in (labels or {}).items():
        words, lines = t.split(), [""]
        for w in words:
            lines[-1] = (lines[-1] + " " + w).strip() if len(lines[-1] + w) < 9 or not lines[-1] else lines[-1]
            if w not in lines[-1].split(): lines.append(w)
        for k, ln in enumerate(lines[-2:]):
            d.text((left + c * colw, top - 56 + k * 25 + (25 if len(lines) == 1 else 0)), ln, fill=(29, 33, 38), font=FT)
    for (r, c), t in (under or {}).items():
        d.text((left + c * colw, top + r * rowh + CELL + 6), t, fill=(29, 33, 38), font=FT)
    return im


HIST = [("fire", 5), ("heart", 2), ("apple", 1), ("golden crown", 4), ("cherry", 4), ("lantern", 6), ("cactus", 5),
        ("owl", 5), ("bell", 7), ("shield", 8), ("coral", 2), ("galaxy", 7), ("pine cone", 8), ("bear cub", 6)]
cells = [(r, c, sprite(g, p, sd)) for r, g in enumerate(GEN) for c, (p, sd) in enumerate(HIST)]
im = labelled(cells, len(HIST), CELL + 8, CELL + 8, top=64, left=76, labels={c: p for c, (p, _) in enumerate(HIST)})
d = ImageDraw.Draw(im)
for r in range(7):
    d.text((0, 64 + r * (CELL + 8) + 34), f"M{r + 1}", fill=(104, 112, 131), font=FTB)
im.save(os.path.join(OUT, "gallery_hist.png"))
UNSEEN = ["magic golem", "candy bell", "black lizard", "crystal lantern", "green candle", "jade strawberry",
          "sealed mask", "burning sun", "plastic octopus", "green tent", "burning mushroom", "ghost wizard"]
assert all(meta["prompts"][idx[p]].get("n_train") == 0 for p in UNSEEN)
cells = [(k // 6, k % 6, sprite("v4skd256mtl", p, 1)) for k, p in enumerate(UNSEEN)]
labelled(cells, 6, 208, CELL + 40, under={(k // 6, k % 6): p for k, p in enumerate(UNSEEN)}).save(os.path.join(OUT, "gallery_unseen.png"))
WALL = ["candle", "tree stump", "fern frond", "acorn", "pouch", "cart wheel", "copper coin", "crystal shard", "barrel",
        "crystal geode", "fence", "wraith"]
blk = 2 * CELL + 6
im = Image.new("RGB", (6 * (blk + 16) - 16, 2 * (blk + 40)), "white"); d = ImageDraw.Draw(im)
for k, p in enumerate(WALL):
    x0, y0 = (k % 6) * (blk + 16), (k // 6) * (blk + 40)
    for sd in range(4):
        im.paste(Image.fromarray(sprite("v4skd256mtl", p, sd + 1)), (x0 + (sd % 2) * (CELL + 6), y0 + (sd // 2) * (CELL + 6)))
    d.text((x0, y0 + blk + 6), p, fill=(29, 33, 38), font=FT)
im.save(os.path.join(OUT, "gallery_wall.png"))
figs["gallery"] = {"history": {"prompts": HIST, "rows": GEN}, "unseen": {"model": "v4skd256mtl", "seed": 1, "prompts": UNSEEN, "note": "n_train == 0 in the bank meta"},
                   "wall": {"model": "v4skd256mtl", "seeds": [1, 2, 3, 4], "prompts": WALL}}

# 5 · blind review row: the real blocks for one base3 row, in the reviewers' A/B/C order, with their real counts
B3 = os.path.join(ROOT, "artifacts", "bank", "blind", "base3")
key = json.load(open(os.path.join(B3, "key.json")))["key"]
rev = {r["i"]: r for f in glob.glob(os.path.join(B3, "review_*.json")) for r in json.load(open(f))}
sheets = json.load(open(os.path.join(B3, "sheets.json")))
pr = {x["i"]: x["prompt"] for v in sheets.values() for x in v}
I = next(i for i, p in pr.items() if p == "moth")
blocks = []
for L in "ABC":
    m = key[str(I)][L]
    blocks.append({"letter": L, "model": m, "rec": rev[I][L]["rec"]})
    save(f"blind_{L}.png", tile([[sprite(m, pr[I], s) for s in range(1, 9)]], gap=2), 3)
figs["blind"] = {"prompt": pr[I], "i": I, "blocks": blocks, "best": rev[I]["best"], "source": "artifacts/bank/blind/base3"}

# 5b · vision-judge example: E1 item "a house" (i 112), seed 2, MP2 model vs Mosaic 7, as the judge saw them
E1P = json.load(open(os.path.join(ROOT, "eval", "prompts_e1.json")))
E1P = E1P["prompts"] if isinstance(E1P, dict) else E1P
VI, VS = 112, 2
opts = [E1P[VI]["noun"]] + E1P[VI]["distractors"]
order = np.random.default_rng([VI, VS - 1]).permutation(5)
vlm = {"prompt": E1P[VI]["prompt"], "seed": VS, "options": [opts[k] for k in order], "answer": "ABCDE"[int(np.where(order == 0)[0][0])], "picked": {}}
for m, bank in (("v3", "v3"), ("v4skd256mtl_g3", "v4skd256mtl")):
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in meta["models"][bank]["palette"]], np.uint8)
    g = np.load(os.path.join(ROOT, "artifacts", "eval", "e1", m, "grids.npz"))["grids"][VI, VS - 1]
    save(f"vlm_{bank}.png", np.kron(pal[g], np.ones((4, 4, 1), np.uint8)))
    raw = {(r["i"], r["s"]): r["mc"] for r in json.load(open(os.path.join(ROOT, "artifacts", "eval", "e1", m, "vlm.json")))["raw"]}
    vlm["picked"][bank] = raw[(VI, VS - 1)]
figs["vlm_mc"] = vlm

# 6 · critique evidence: all 8 seeds, MP2 model vs Mosaic 7
CRIT = "brick"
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

# 9 · how-we-worked story: "crab", seeds 1-4, before / teacher / after distillation / more drawings
for g in ("v4s", "v4sb", "v4skd", "v4skd256", "v4skd256m"):
    save(f"kd_crab_{g}.png", tile([[sprite(g, "crab", sd) for sd in range(1, 5)]], gap=2))
figs["kd_crab"] = {"prompt": "crab", "seeds": [1, 2, 3, 4], "models": ["v4s", "v4sb", "v4skd", "v4skd256", "v4skd256m"]}

# 10 · AI slide: the teacher's sprites at the end of training (loss said "overfit")
save("teacher_snake.png", tile([[sprite("v4sb", "snake", sd) for sd in range(1, 5)]], gap=2))
figs["teacher_snake"] = {"model": "v4sb", "prompt": "snake", "seeds": [1, 2, 3, 4]}

# 4 · training slide: the teacher's drawings and the student's, same prompts, seed 1 (prompts picked where both read)
KD = ["apple", "treasure chest", "bat", "owl", "fish", "dragon", "tree"]
for g, nm in (("v4sb", "kd_teacher.png"), ("v4skd256m", "kd_student.png")):
    save(nm, tile([[sprite(g, p, 1) for p in KD]], gap=3))
figs["kd_pairs"] = {"prompts": KD, "seed": 1, "rows": ["v4sb", "v4skd256m"]}

json.dump(figs, open(os.path.join(OUT, "figs.json"), "w"), indent=1)
print(json.dumps(figs["blind"]))
