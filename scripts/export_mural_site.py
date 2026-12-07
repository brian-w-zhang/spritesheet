"""Export Mural scenes for the bank site's atlas (tools/bank-site/public/data/mural/).

  uv run python scripts/export_mural_site.py [--n-eval 160]
Prompts: the deck's figure prompts, the subject+forest composition probe, a set of hand-written prompts (some on purpose
outside what the generator writes, to show the limits), then held-out generator captions (eval seed 777). Every prompt
is drawn with seeds 1-8 by mural1 and mural2 with the same fixed Gumbel noise as scripts/eval_mural.py (and the sheet).
Writes meta.json (prompts, models, palettes) and sprites_<model>.gz (uint8 class ids, [prompt*8 + seed-1][96*96]).
Also writes artifacts/metrics/mural_site_detect.json: what mural.detect finds in each exported scene (for the gallery
review in docs/09).
"""
import argparse, gzip, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402

from eval_mural import load, draw, FIG, HERO, COMPOSE, PROBE3  # noqa: E402
from spritesheet.mural import detect, scene as S, tiles as TL  # noqa: E402
from spritesheet.mural.train_mural import eval_set  # noqa: E402

OUT = os.path.join(ROOT, "tools", "bank-site", "public", "data", "mural")
MODELS = {"mural1": ("Mural 1", "First scene model: 30k steps; the generator never captioned trees beside a subject"),
          "mural2": ("Mural 2", "Mural 1 + tree captions, 10k-step fine-tune; the build on the probe sheet"),
          "mural3": ("Mural 3", "Mural 2 fine-tuned 20k steps on the D-67 generator: hills, counts, two subjects, castle size")}
# hand-written: in-distribution phrasings first, then a few the generator never writes (honest limits)
FREE = ["a quiet village at dusk", "two houses in the snow at night", "a castle on a mountain", "a lighthouse at night",
        "a boat on the sea at sunset", "a tent in the desert", "a forest in the snow", "mountains by the lake",
        "a house by the sea", "a castle in the desert at sunset", "a campsite under the stars", "a village by the lake",
        "a cottage in the woods at night", "a small house with a few trees", "a boat on a lake at night",
        "a castle by the sea", "pine trees in the snow at sunset", "a desert at night",
        # outside the generator's vocabulary or structure
        "a dragon over the castle", "a city at night", "a busy harbour with many boats", "a waterfall in the jungle",
        "an empty field", "a castle and a lighthouse"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=160)
    a = ap.parse_args()
    caps, _, _ = eval_set(600, 777)
    seen, prompts = set(), []
    lead = FIG + [HERO] + [p for p, _ in PROBE3] + [c for c, _ in COMPOSE] + FREE
    for p in lead + caps:
        if p not in seen and len(prompts) < len(set(lead)) + a.n_eval:
            seen.add(p); prompts.append(p)
    os.makedirs(OUT, exist_ok=True)
    meta = {"prompts": prompts, "order": list(MODELS), "models": {}, "seeds": list(range(1, 9)),
            "groups": {"figure": len(FIG) + 1, "probe3": len(PROBE3), "compose": len(COMPOSE), "free": len(FREE),
                       "held_out": len(prompts) - len(set(lead))},
            "free_outside": FREE[-6:]}
    pal = ["#d8d4dd"] + list(TL.PALETTE)
    det = {}
    for k, (lab, desc) in MODELS.items():
        net, cfg, vocab = load(os.path.join(ROOT, "artifacts", "model", k))
        tau = cfg.get("tau") or 0.8
        grids = np.stack([draw(net, vocab, prompts, sd, tau, cfg["T"], cfg["Kp"]) for sd in range(1, 9)], 1)  # [P, 8, 144]
        cls = np.stack([TL.render(g.reshape(S.G, S.G)) for g in grids.reshape(-1, S.G * S.G)]).astype(np.uint8)
        open(os.path.join(OUT, f"sprites_{k}.gz"), "wb").write(gzip.compress(cls.tobytes(), 9))
        meta["models"][k] = {"label": lab, "desc": desc, "n": int(cls.shape[1]), "palette": pal}
        det[k] = [[{kk: (sorted(v) if isinstance(v, set) else v) for kk, v in detect.attrs_of(g.reshape(S.G, S.G)).items()}
                   | {"broken": int(detect.broken(g.reshape(S.G, S.G)))} for g in row] for row in grids]
        print(k, cls.shape, round(os.path.getsize(os.path.join(OUT, f"sprites_{k}.gz")) / 1e6, 2), "MB")
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), separators=(",", ":"))
    json.dump({"prompts": prompts, "detect": det}, open(os.path.join(ROOT, "artifacts", "metrics", "mural_site_detect.json"), "w"))


if __name__ == "__main__":
    main()
