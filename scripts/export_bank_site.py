"""Export the generation bank for the public website (tools/bank-site, Next.js static export on Vercel).

  uv run python scripts/export_bank_site.py
Reads artifacts/bank/index.html (the PUBLIC viewer: our models' sprites only, never index_local.html, which embeds
licensed PixelGPT sprites) and writes tools/bank-site/public/data/:
  meta.json            prompts, seeds, per-model palette/labels/scores, visual-review verdicts
  sprites_<model>.gz   gzip of uint8 palette indices, [prompt*8 + seed-1][N*N] (the browser inflates it)
"""
import base64, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "artifacts", "bank", "index.html")
OUT = os.path.join(ROOT, "tools", "bank-site", "public", "data")


# Display names (D-64; Mosaic = sprite models, Mural = reserved for the scene model). Internal keys stay as they are (metrics files use them); the site shows these.
# One generation = one distinct strategy; Mini/Small/(none)/Large = width; ".1" = same recipe, more data.
NAMES = {
    "v1": ("Mosaic 1", 1, "One-pass conv decoder, 32x32 (MP2)"),
    "v2": ("Mosaic 2", 2, "Masked discrete diffusion, 32x32 (MP2)"),
    "v3": ("Mosaic 3", 3, "Patch transformer over 3x3 colour patches; the MP2 demo"),
    "v4s": ("Mosaic 4", 4, "Palette + shape-slot tokens (0.8M params)"),
    "v4sb": ("Mosaic 4 Large", 4, "Bigger slot-token model, 5.3M; the teacher for Mosaic 5-7"),
    "v4skd": ("Mosaic 5 Mini", 5, "Distilled from 4 Large, 200k teacher samples, width 128"),
    "v4skd192": ("Mosaic 5 Small", 5, "Distilled, 200k teacher samples, width 192"),
    "v4skd256": ("Mosaic 5", 5, "Distilled, 200k teacher samples, width 256 (2.7M)"),
    "v4skd192m": ("Mosaic 6 Small", 6, "Distilled on 1M teacher samples, width 192"),
    "v4skd256m": ("Mosaic 6", 6, "Distilled on 1M teacher samples, width 256 (2.7M)"),
    "v4skd256m2": ("Mosaic 6.1", 6, "Mosaic 6 on 2M teacher samples"),
    "v4skd256mt": ("Mosaic 7 Preview", 7, "Mosaic 6 + size control ('tiny X' draws small), short fine-tune"),
    "v4skd256mtl": ("Mosaic 7", 7, "Mosaic 6 + size control, full fine-tune; the current Sheets demo build"),
    "v4skd256mb": ("Mosaic 8", 8, "Mosaic 7 fine-tuned on filtered teacher drawings (best of 4 per caption, picked by a judge); same size (2.7M)"),
}


def main():
    html = open(SRC).read()
    data = json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))
    if "real" in data:
        sys.exit("refusing: this bank page embeds real training sprites")
    os.makedirs(OUT, exist_ok=True)
    meta = {"prompts": [{k: p.get(k) for k in ("prompt", "category", "base", "axis", "n_train")} for p in data["prompts"]],
            "seeds": data["seeds"], "models": {}, "review": {}}
    for k, m in data["models"].items():
        raw = base64.b64decode(m["sprites"])
        if raw[:2] != b"\x1f\x8b":
            sys.exit(f"{k}: sprites are not gzip; regenerate the bank with scripts/gen_bank.py")
        open(os.path.join(OUT, f"sprites_{k}.gz"), "wb").write(raw)
        name, gen, desc = NAMES.get(k, (k, 0, m["label"]))
        meta["models"][k] = {"label": name, "gen": gen, "desc": desc, "key": k, "n": m["n"], "palette": m["palette"],
                             "score": [round(x, 2) for x in m["score"]]}
    for k, rv in (data.get("review") or {}).items():
        meta["review"][k] = {i: {f: r.get(f) for f in ("best_seed", "verdict", "good_seeds", "note", "shortlist") if r.get(f) is not None}
                             for i, r in rv.items()}
    order = list(NAMES)[::-1]   # newest generation first, as listed in NAMES (bottom = newest)
    meta["models"] = dict(sorted(meta["models"].items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else -1))
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), separators=(",", ":"))
    for f in sorted(os.listdir(OUT)):
        print(f, round(os.path.getsize(os.path.join(OUT, f)) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
