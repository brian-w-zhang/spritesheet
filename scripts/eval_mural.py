"""Evaluate a Mural model (D-66): prompt adherence and broken structures on held-out generated captions.

For N held-out scenes (eval seed 777, never seen in training: training draws fresh scenes from seed+100) the model
draws each caption with S fixed seeds. Scores, all read back from the tile grid by mural.detect:
  adherence  share of attributes NAMED in the caption that the drawing shows (time, ground, water, mountains, subject)
  broken     mean count of structural errors per scene (a roof without a wall, a tree top without a trunk, ...)
Two reference rows put the numbers in context:
  generator  the generator's own scenes for the same captions (upper bound for adherence, broken should be 0)
  shuffled   the model drawing a DIFFERENT held-out caption, scored against this one (chance level)
Writes artifacts/metrics/<name>_eval.json and, with --figure, the deck's fixed-prompt sample grid.

uv run python scripts/eval_mural.py --model artifacts/model/mural1 [--figure]
"""
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from spritesheet import tokenizer as T, reference_p as RP  # noqa: E402
from spritesheet.patchgpt import PatchGPT, sample_guided  # noqa: E402
from spritesheet.mural import detect, scene as S, tiles as TL  # noqa: E402
from spritesheet.mural.train_mural import adherence, eval_set, SNAP  # noqa: E402

FIG = ["a castle at night", "a village in the snow", "a lighthouse by the sea at sunset", "a tent under the stars",
       "a boat on a lake", "a desert with mountains", "a cabin in the forest", "houses by the lake at dusk"]
HERO = "a castle by the lake at night"
# deck figure for Mural 3 (D-67): the generator's new abilities, seed 1, no picking
FIG3 = ["a castle on a hill", "two boats on the lake", "a castle and a village", "a big castle at night",
        "three houses in the snow", "a lighthouse by the sea at sunset", "a cabin next to a tent in the forest",
        "two tents under the stars"]
# subject + forest compositions (the first Mural generator never captioned trees beside another subject)
COMPOSE = [("a cabin in the forest", "house"), ("a castle in the woods", "castle"), ("a tent in the forest at night", "tent"),
           ("a small house in a pine forest in the snow", "house"), ("a village in the forest", "village"),
           ("a cottage in the woods at sunset", "house")]

# Mural 3 probes (D-67): (prompt, test on detect.attrs_of output)
PROBE3 = [("a castle on a hill", lambda d: "castle" in d["on_hill"]),
          ("a house on a hill at sunset", lambda d: "house" in d["on_hill"]),
          ("two boats on the lake", lambda d: d["boats"] == 2),
          ("three houses in the snow", lambda d: d["houses"] == 3),
          ("two tents under the stars", lambda d: d["tents"] == 2),
          ("a big castle at night", lambda d: any(w >= 5 for w in d["castle_widths"])),
          ("a small castle in the desert", lambda d: 3 in d["castle_widths"]),
          ("a lighthouse and a boat by the sea", lambda d: {"lighthouse", "boat"} <= d["subjects"]),
          ("a castle and a village", lambda d: "castle" in d["subjects"] and d["houses"] >= 2),
          ("a cabin next to a tent in the forest", lambda d: d["houses"] >= 1 and d["tents"] >= 1)]


def load(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    wv = np.load(os.path.join(ROOT, "data", "build", "v3", "wordvec.npy"))
    net = PatchGPT(cfg, wv)
    net.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cpu"))
    net.emb_noise = 0.0
    net._src = os.path.relpath(d, ROOT)
    return net.eval(), cfg, T.load_vocab(os.path.join(d, "vocab.txt"))


@torch.no_grad()
def draw(net, vocab, caps, seed, tau, Tn, Kp, bs=128):
    out = []
    for i in range(0, len(caps), bs):
        c = caps[i:i + bs]
        ids = torch.tensor([T.encode(x, vocab) for x in c])
        noise = torch.tensor(np.stack([RP.gumbel(seed, Tn, Kp)] * len(c)), dtype=torch.float32)
        out.append(sample_guided(net, None, ids, noise, 0.0, tau).numpy())
    return np.concatenate(out)


def score(caps, attrs, grids):
    r = adherence(caps, attrs, grids)
    r["broken_per_scene"] = round(float(np.mean([detect.broken(g.reshape(S.G, S.G)) for g in grids])), 4)
    r["broken_share"] = round(float(np.mean([detect.broken(g.reshape(S.G, S.G)) > 0 for g in grids])), 4)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the metrics file name")
    ap.add_argument("--figure-only", action="store_true", help="skip the eval, only write the deck figure")
    ap.add_argument("--fig3", action="store_true", help="use the Mural 3 figure prompts (FIG3)")
    a = ap.parse_args()
    net, cfg, vocab = load(a.model)
    tau = a.tau or cfg.get("tau") or 0.8
    Tn, Kp = cfg["T"], cfg["Kp"]
    if a.figure_only:
        return figure(net, vocab, tau, Tn, Kp, FIG3 if a.fig3 else FIG)
    caps, attrs, gen = eval_set(a.n, 777)
    rows = [score(caps, attrs, draw(net, vocab, caps, s, tau, Tn, Kp)) for s in range(1, a.seeds + 1)]
    model = {k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 4)
             for k in rows[0] if k != "n_named"}
    model["per_seed_overall"] = [r["overall"] for r in rows]
    shift = caps[1:] + caps[:1]
    shuffled = score(caps, attrs, draw(net, vocab, shift, 1, tau, Tn, Kp))
    comp = {}
    for p, subj in COMPOSE:
        ok = []
        for sd in range(1, 9):
            d = detect.attrs_of(draw(net, vocab, [p], sd, tau, Tn, Kp)[0].reshape(S.G, S.G))
            ok.append(bool((subj in d["subjects"] or (subj == "house" and "village" in d["subjects"])) and d["trees"] >= 3))
        comp[p] = round(sum(ok) / len(ok), 3)
    probe3 = {}
    for p, test in PROBE3:
        ok = [bool(test(detect.attrs_of(draw(net, vocab, [p], sd, tau, Tn, Kp)[0].reshape(S.G, S.G)))) for sd in range(1, 9)]
        probe3[p] = round(sum(ok) / len(ok), 3)
    name = os.path.basename(a.model.rstrip("/"))
    res = {"model": name, "n_captions": a.n, "seeds": a.seeds, "tau": tau, "eval_seed": 777,
           "model_scores": model, "n_named": rows[0]["n_named"],
           "generator": score(caps, attrs, gen), "shuffled_captions_seed1": shuffled,
           "compositions_subject_and_3plus_trees_8_seeds": comp,
           "mural3_probes_8_seeds": probe3, "mural3_probes_mean": round(float(np.mean(list(probe3.values()))), 3),
           "note": "adherence is read back from the tile grid by mural.detect; shuffled = chance level"}
    out = os.path.join(ROOT, "artifacts", "metrics", f"{name}_eval{a.tag}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    if a.figure:
        figure(net, vocab, tau, Tn, Kp, FIG3 if a.fig3 else FIG)


def figure(net, vocab, tau, Tn, Kp, fig):
    if True:
        from PIL import Image
        img_dir = os.path.join(ROOT, "docs", "slides", "mp3", "img")
        g = draw(net, vocab, fig, 1, tau, Tn, Kp)
        ims = [np.pad(TL.rgb(TL.render(x.reshape(S.G, S.G))), ((3, 3), (3, 3), (0, 0)), constant_values=255) for x in g]
        im = np.concatenate([np.concatenate(ims[:4], 1), np.concatenate(ims[4:], 1)], 0)
        Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), Image.NEAREST).save(os.path.join(img_dir, "mural_samples.png"))
        h = draw(net, vocab, [HERO], 1, tau, Tn, Kp)[0]
        hi = TL.rgb(TL.render(h.reshape(S.G, S.G)))
        Image.fromarray(hi).resize((hi.shape[1] * 4, hi.shape[0] * 4), Image.NEAREST).save(os.path.join(img_dir, "mural_hero.png"))
        json.dump({"prompts": fig, "hero": HERO, "seed": 1, "tau": tau, "model": getattr(net, "_src", None)},
                  open(os.path.join(img_dir, "mural_samples.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
