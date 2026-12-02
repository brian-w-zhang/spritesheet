"""Size control check: does "tiny X" / "giant X" change the drawn size?  (D-58 follow-up)

  uv run python scripts/size_check.py v4s_a@g=0.75:t=0.8:u=v4s_u48 v4s_tiny@g=0.75:t=0.8:u=v4s_u48
Writes artifacts/metrics/size_check.json: per model, mean foreground fraction (non-background pixels / 576) for
"tiny X", "X", "giant X" over a fixed list of 20 objects x 8 seeds, plus the tiny/plain area ratio with a bootstrap CI
over objects. CPU only (torch twin), so it does not touch the GPU queue.
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eval_v3 import Model  # noqa: E402

OBJ = ["cat", "dog", "frog", "fox", "owl", "bird", "fish", "turtle", "rabbit", "dragon", "slime", "ghost",
       "sword", "shield", "potion", "crown", "mushroom", "tree", "house", "apple"]
SEEDS = list(range(1, 9))


def boot(x, n=10000):
    x = np.asarray(x); m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


res = {"objects": OBJ, "seeds": SEEDS, "models": {}}
for spec in sys.argv[1:]:
    m = Model(spec)
    out = {}
    for pre in ("tiny ", "", "giant "):
        P = [f"{pre}{o}" for o in OBJ for _ in SEEDS]
        S = [s for _ in OBJ for s in SEEDS]
        g, _ = m.generate(P, S)
        fg = (np.asarray(g).reshape(len(P), -1) != 0).mean(1).reshape(len(OBJ), len(SEEDS)).mean(1)
        out[pre.strip() or "plain"] = fg
    r = {k: round(float(v.mean()), 4) for k, v in out.items()}
    r["tiny_over_plain"] = round(float((out["tiny"] / out["plain"]).mean()), 3)
    r["tiny_over_plain_ci95"] = boot(out["tiny"] / out["plain"])
    r["giant_over_plain"] = round(float((out["giant"] / out["plain"]).mean()), 3)
    r["giant_over_plain_ci95"] = boot(out["giant"] / out["plain"])
    res["models"][spec] = r
    print(spec, r, flush=True)
json.dump(res, open(os.path.join(ROOT, "artifacts", "metrics", (sys.argv[0] and os.environ.get("SIZE_OUT", "size_check.json"))), "w"), indent=1)
