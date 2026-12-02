"""Human blind naming test (MP2 critique: "a human, not a model, should say what the sprites are").

  uv run python scripts/make_naming_test.py --models v3,v4skd192,v4skd256 --prompts 48
  uv run python scripts/make_naming_test.py --score answers.json      # after collecting answers (see below)

Samples --prompts base prompts from the nameable part of the generation bank (fixed rule below, not picked) and, for each prompt and model,
2 random seeds. The page (artifacts/bank/naming/index.html) shows each viewer one sprite per prompt, models rotated so
every viewer sees each model equally often, and asks "what is this?" in free text. The page holds only opaque sprite
ids and pixels: prompts and models are in artifacts/bank/naming/key.json (gitignored with the rest of artifacts/bank).
Answers come back as JSON {viewer: {sprite_id: answer}} (exported from the artifact's db, or pasted answer codes);
--score writes artifacts/metrics/naming_human.json with the answers next to the prompt, ready for match grading
(an answer counts when it names the prompt's object; synonyms count, e.g. "bunny" for rabbit).
"""
import argparse, base64, io, json, os, sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from bank_blind_sheets import load  # noqa: E402

SKIP = ("17_materials_and_components", "20_scenes_and_abstract", "99_uncategorized")
OUT = os.path.join(ROOT, "artifacts", "bank", "naming")


def png(pix):
    b = io.BytesIO()
    Image.fromarray(pix).save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def make(a):
    data, mods = load()
    show = a.models.split(",")
    S = len(data["seeds"])
    base = [i for i, p in enumerate(data["prompts"]) if p.get("axis", "base") in ("base", "demo")]
    # nameable pool (fixed rule, not hand-picked): the first --per-cat prompts of every category except materials,
    # abstract scenes and uncategorized, whose prompts ("hover", "grid", "plasma") no stranger could name
    cats = {}
    for i in base:
        c = data["prompts"][i]["category"]
        if c not in SKIP:
            cats.setdefault(c, []).append(i)
    pool = [i for c in sorted(cats) for i in cats[c][: a.per_cat]]
    rng = np.random.default_rng(a.seed)
    pick = sorted(rng.choice(pool, a.prompts, replace=False).tolist())
    items, key, groups = [], {}, []
    ids = rng.permutation(len(pick) * len(show) * 2).tolist()   # opaque ids, unrelated to model or prompt order
    for g, i in enumerate(pick):
        grp = []
        for m in show:                                           # order inside a group = model order (page rotates)
            grid, pal = mods[m]
            seeds = rng.choice(S, 2, replace=False)
            pair = []
            for s in seeds:
                sid = f"s{ids.pop():03d}"
                key[sid] = {"prompt": data["prompts"][i]["prompt"], "base": data["prompts"][i].get("base"),
                            "model": m, "seed": int(data["seeds"][s]), "bank_index": i}
                items.append({"id": sid, "src": png(pal[grid[i * S + s]])})
                pair.append(sid)
            grp.append(pair)
        groups.append(grp)
    os.makedirs(OUT, exist_ok=True)
    json.dump({"models": show, "prompts": a.prompts, "per_cat": a.per_cat, "pool": len(pool), "seed": a.seed, "key": key}, open(os.path.join(OUT, "key.json"), "w"), indent=0)
    tpl = open(os.path.join(ROOT, "tools", "naming", "template.html")).read()
    payload = json.dumps({"groups": groups, "src": {it["id"]: it["src"] for it in items}}).replace("<", "\\u003c")
    open(os.path.join(OUT, "index.html"), "w").write(tpl.replace("/*DATA*/null", payload))
    print(f"{len(items)} sprites, {len(groups)} prompts, models {show} -> {OUT}/index.html")


def score(a):
    K = json.load(open(os.path.join(OUT, "key.json")))
    ans = json.load(open(a.score))
    rows = [{"viewer": v, "id": sid, "answer": t, **K["key"][sid]} for v, d in ans.items() for sid, t in d.items()
            if sid in K["key"]]
    p = os.path.join(ROOT, "artifacts", "metrics", "naming_human_rows.json")
    json.dump({"models": K["models"], "viewers": len(ans), "rows": rows}, open(p, "w"), indent=1)
    print(f"{len(rows)} answers from {len(ans)} viewers -> {p} (grade 'match' per row, then summarise)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="v3,v4skd192,v4skd256")
    ap.add_argument("--prompts", type=int, default=48)
    ap.add_argument("--per-cat", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--score", default=None)
    a = ap.parse_args()
    score(a) if a.score else make(a)


if __name__ == "__main__":
    main()
