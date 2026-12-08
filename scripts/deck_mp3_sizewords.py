"""Scale adjectives on Mosaic 7: plain / tiny / small / little / giant, same objects and seeds (CPU torch twin).

  uv run python scripts/deck_mp3_sizewords.py → artifacts/metrics/size_words_m7.json, docs/slides/mp3/img/sizewords.png
Training (D-58) shrank 10% of real sprites 2x and prefixed one of "tiny" / "small" / "little"; the bank only has
"tiny" and "giant" prompts, so this checks all three trained words plus "giant" on the size_check.py object list.
Area = foreground pixels / 576, mean over 20 objects x seeds 1-8; ratio is to the plain prompt, 95% bootstrap CI over objects.
"""
import json, os, sys
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eval_v3 import Model  # noqa: E402
from size_check import OBJ, SEEDS, boot  # noqa: E402

SPEC = "v4s_kd256m_tiny_long@g=0.3:t=0.8:u=v4s_u48"   # Mosaic 7 (the sheet build's source and settings)
WORDS = ["", "tiny", "small", "little", "giant"]
m = Model(SPEC)
fg, grids = {}, {}
for w in WORDS:
    P = [f"{w} {o}".strip() for o in OBJ for _ in SEEDS]; S = [s for _ in OBJ for s in SEEDS]
    g, _ = m.generate(P, S)
    g = np.asarray(g).reshape(len(OBJ), len(SEEDS), 24, 24)
    grids[w or "plain"] = g
    fg[w or "plain"] = (g != 0).mean((2, 3)).mean(1)
res = {"spec": SPEC, "objects": OBJ, "seeds": SEEDS, "area": {k: round(float(v.mean()), 4) for k, v in fg.items()}, "ratio_to_plain": {}}
for k in fg:
    if k != "plain":
        r = fg[k] / fg["plain"]
        res["ratio_to_plain"][k] = {"mean": round(float(r.mean()), 3), "ci95": boot(r)}
json.dump(res, open(os.path.join(ROOT, "artifacts", "metrics", "size_words_m7.json"), "w"), indent=1)
print(json.dumps(res["ratio_to_plain"]))

# figure: rows = words, columns = 6 objects at seed 2 for every object (no per-object picking)
SHOW, SEED = ["apple", "house", "tree", "sword", "shield", "fox"], 2
C, G = 96, 24
im = np.full((len(WORDS) * C + (len(WORDS) - 1) * G, len(SHOW) * C + (len(SHOW) - 1) * G, 3), 255, np.uint8)
for r, w in enumerate(WORDS):
    for c, o in enumerate(SHOW):
        a = m.rgb[grids[w or "plain"][OBJ.index(o), SEEDS.index(SEED)]]
        im[r * (C + G):r * (C + G) + C, c * (C + G):c * (C + G) + C] = np.kron(a, np.ones((4, 4, 1), np.uint8))
Image.fromarray(im).save(os.path.join(ROOT, "docs", "slides", "mp3", "img", "sizewords.png"))
