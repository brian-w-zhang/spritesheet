"""Sprite grids for the MP3 deck diagrams, read from the generation bank (same pixels as the sheet).

  uv run python scripts/deck_mp3_sprites.py → docs/slides/mp3/sprites.js (window.SP)
"""
import gzip, json, os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANK = os.path.join(ROOT, "tools", "bank-site", "public", "data")
meta = json.load(open(os.path.join(BANK, "meta.json")))
idx = {p["prompt"]: i for i, p in enumerate(meta["prompts"])}
cache = {}


def grid(model, prompt, seed):
    m = meta["models"][model]
    if model not in cache:
        cache[model] = np.frombuffer(gzip.open(os.path.join(BANK, f"sprites_{model}.gz")).read(), np.uint8)
    n = m["n"]
    a = cache[model].reshape(-1, n, n)[idx[prompt] * 8 + seed - 1]
    return {"g": a.tolist(), "pal": m["palette"], "prompt": prompt, "seed": seed, "model": m["label"]}


WANT = {
    "potion": ("v4skd256mtl", "red potion", 5),
    "potion3": ("v3", "red potion", 5),
    "frog": ("v4skd256mtl", "frog", 5),
    "crown": ("v4skd256mtl", "golden crown", 1),
    "crab": ("v4skd256mtl", "crab", 1),
    "mush": ("v4skd256mtl", "red mushroom", 3),
}
for name, q in [("tinyheart", "tiny heart"), ("tinychest", "tiny treasure chest"), ("tinyfrog", "tiny frog")]:
    if q in idx:
        WANT[name] = ("v4skd256mtl", q, 2)
out = {k: grid(*v) for k, v in WANT.items()}
open(os.path.join(ROOT, "docs", "slides", "mp3", "sprites.js"), "w").write("window.SP=" + json.dumps(out, separators=(",", ":")) + ";\n")
print({k: (v["model"], v["prompt"], len(v["g"])) for k, v in out.items()})
