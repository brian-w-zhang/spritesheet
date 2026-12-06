"""Add new prompts to the existing generation bank, drawn by every model already in it (same configs, same seeds).

  uv run python scripts/bank_add_prompts.py raven "black raven" [--category 21_requested]

For each model in artifacts/bank/index.html: rebuilds it from its spec (bank_summary.json "added", or gen_bank.MODELS
for v1-v3), first regenerates one sprite already in the bank and requires it to match pixel for pixel (same pipeline as
the bank), then draws the new prompts x the bank's seeds and scores them with CLIP on the bank's existing scale.
Appends to index.html (public; index_local.html is left unchanged). Then run scripts/export_bank_site.py.
Writes artifacts/metrics/bank_added_prompts.json.
"""
import argparse, base64, gzip, json, os, re, sys, time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from spritesheet import evaluate as E  # noqa: E402
from eval_v3 import Model  # noqa: E402
from gen_bank import OUT, MODELS, b64, clip_on, real_ids  # noqa: E402

RX = re.compile(r"const DATA = (\{.*?\});\n", re.S)


def unb64(s, n):
    return np.frombuffer(gzip.decompress(base64.b64decode(s)), np.uint8).reshape(-1, n, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", nargs="+")
    ap.add_argument("--category", default="21_requested")
    a = ap.parse_args()
    path = os.path.join(OUT, "index.html")
    data = json.loads(RX.search(open(path).read()).group(1))
    have = {p["prompt"] for p in data["prompts"]}
    new = [p.strip().lower() for p in a.prompts if p.strip().lower() not in have]
    if not new:
        sys.exit("all prompts are already in the bank")
    seeds = data["seeds"]
    summary = json.load(open(os.path.join(ROOT, "artifacts", "metrics", "bank_summary.json")))
    specs = {k: summary.get("added", {}).get(k, {}).get("spec") or MODELS.get(k) for k in data["models"]}
    z = np.load(os.path.join(ROOT, "data", "build", "v3", "imgs_24.npz"), allow_pickle=True)
    tr = z["split"] == 0
    caps, imgs = z["caption"][tr], z["imgs"][tr]
    entries = [{"prompt": p, "category": a.category, "base": p.split()[-1], "axis": "base"} for p in new]
    rid = real_ids(entries, caps)                       # also sets n_train
    report = {"prompts": new, "category": a.category, "models": {}, "time": time.strftime("%Y-%m-%d %H:%M")}
    grids, pals = {}, {}
    for k, m in data["models"].items():
        if not specs[k]:
            sys.exit(f"no spec for {k}")
        mod = Model(specs[k])
        n = m["n"]
        pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in m["palette"]], np.uint8)
        assert np.array_equal(np.asarray(mod.rgb, np.uint8)[:len(pal)], pal), f"{k}: palette differs from the bank"
        old = unb64(m["sprites"], n)
        j = 9 * len(seeds) + 2                             # one stored sprite: prompt 9, third seed
        g0, _ = mod.generate([data["prompts"][j // len(seeds)]["prompt"]], [seeds[j % len(seeds)]])
        same = bool((np.asarray(g0[0]) == old[j]).all())
        if not same:
            sys.exit(f"{k}: regenerated sprite does not match the bank; refusing to mix pipelines")
        g, _ = mod.generate([p for p in new for _ in seeds], [s for _ in new for s in seeds])
        grids[k], pals[k] = np.asarray(g, np.uint8), pal
        report["models"][k] = {"spec": specs[k], "bank_sprite_reproduced": same}
        print(k, "ok", flush=True)

    img, txt = clip_on(E.Clip(), "cpu")
    t_emb = txt([f"pixel art of {p}" for p in new])
    rpal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in data["models"]["v3"]["palette"]], np.uint8)
    cent = []
    for r in rid:
        e = img([rpal[imgs[i]] for i in r]).mean(0) if len(r) else torch.zeros(t_emb.shape[1])
        cent.append(torch.nn.functional.normalize(e, dim=0) if len(r) else e)
    cent = torch.stack(cent)
    pidx = np.repeat(np.arange(len(new)), len(seeds))
    allct = np.concatenate([np.array(m["clip_text"]) for m in data["models"].values()])
    allcr = np.concatenate([np.array(m["clip_real"]) for m in data["models"].values()])
    for f in ("index.html",):                      # index_local.html (real-sprite strips per prompt) is left as is
        p = os.path.join(OUT, f)
        html = open(p).read()
        d = json.loads(RX.search(html).group(1))
        d["prompts"] += entries
        for k, m in d["models"].items():
            e = img([pals[k][x] for x in grids[k]])
            ct, cr = (e * t_emb[pidx]).sum(1).numpy(), (e * cent[pidx]).sum(1).numpy()
            sc = ((ct - allct.mean()) / allct.std() + (cr - allcr.mean()) / allcr.std()) / 2
            all_px = np.concatenate([unb64(m["sprites"], m["n"]), grids[k]])
            m["sprites"] = b64(all_px.reshape(len(all_px), -1))
            m["clip_text"] += np.round(ct, 4).tolist()
            m["clip_real"] += np.round(cr, 4).tolist()
            m["score"] += np.round(sc, 3).tolist()
            report["models"][k]["mean_clip_text"] = round(float(ct.mean()), 4)
        open(p, "w").write(RX.sub(lambda _: "const DATA = " + json.dumps(d) + ";\n", html, count=1))
        print("wrote", p, len(d["prompts"]), "prompts")
    report["n_train"] = {e["prompt"]: e["n_train"] for e in entries}
    out = os.path.join(ROOT, "artifacts", "metrics", "bank_added_prompts.json")
    prev = json.load(open(out)) if os.path.exists(out) else {"runs": []}
    prev["runs"].append(report)
    json.dump(prev, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
