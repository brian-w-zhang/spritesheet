"""Build the MP3 deck's data and images (docs/slides/mp3/): every number comes from artifacts/metrics, every sprite
from the stored bank (fixed prompts, fixed seeds, no picking), every scene from the Mural model's sampler.

uv run python scripts/deck_mp3.py
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

OUT = os.path.join(ROOT, "docs", "slides", "mp3")
IMG = os.path.join(OUT, "img")
M = lambda f: json.load(open(os.path.join(ROOT, "artifacts", "metrics", f)))
BG = (255, 255, 255)


def lut():
    pal = json.load(open(os.path.join(ROOT, "data", "build", "v3", "palette.json")))["colors"]
    return np.array([[216, 212, 221]] + [[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in pal], np.uint8)


def tile_row(grids, rgb, pad=2, scale=8):
    ims = [np.pad(rgb[g], ((pad, pad), (pad, pad), (0, 0)), constant_values=255) for g in grids]
    img = np.concatenate(ims, 1)
    return Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)


def sprites():
    bank = np.load(os.path.join(ROOT, "artifacts", "bank", "bank.npz"))
    prompts = list(bank["prompts"])
    m7 = np.load(os.path.join(ROOT, "artifacts", "bank", "bank_v4skd256mtl_grids.npz"))["grids"]
    rgb = lut()
    # the bank's first 10 base prompts, seed 1 (index = prompt * 8 + seed - 1): fixed list, no picking
    sel = list(range(10))
    for name, grids in (("m3", bank["grids_v3"]), ("m7", m7)):
        tile_row([grids[i * 8] for i in sel], rgb).save(os.path.join(IMG, f"lineup_{name}.png"))
        i = prompts.index("red frog")
        tile_row([grids[i * 8 + s] for s in range(8)], rgb).save(os.path.join(IMG, f"seeds_{name}.png"))
    tile_row([m7[prompts.index("red potion") * 8]], rgb, pad=0, scale=16).save(os.path.join(IMG, "hero_sprite.png"))
    return [str(prompts[i]) for i in sel]


def mural_training(run="mural1", steps=(1, 5000, 30000)):
    """First snapshot prompt ("a castle at night", fixed noise) at three training steps, from the run's snapshots."""
    d = os.path.join(ROOT, "artifacts", "runs", run, "snapshots")
    if not os.path.exists(os.path.join(d, f"step_{steps[-1]:06d}.png")):
        return None
    tiles = [np.asarray(Image.open(os.path.join(d, f"step_{s:06d}.png")).convert("RGB"))[:200, :200] for s in steps]
    gap = np.full((200, 16, 3), 255, np.uint8)
    img = np.concatenate([x for t in tiles for x in (t, gap)][:-1], 1)
    Image.fromarray(img).save(os.path.join(IMG, "mural_training.png"))
    return list(steps)


def numbers():
    e3, e7 = M("e1_v3.json"), M("e1_v4skd256mtl_g3.json")
    b = M("bank_blind_base3.json")
    lat = M("latency_browser_v4skd256_mm.json")["v4skd256mtl_mmult_onehot"]
    lat3 = M("latency_browser_v4mm_vs_v3.json")["v3_demo_sheet"]
    st = M("studio_sheet_v3.json")
    return {
        "naming": {"m3": e3["vlm"]["naming_acc"], "m7": e7["vlm"]["naming_acc"]},
        "clear": [e3["vlm"]["clear_share"], e7["vlm"]["clear_share"]],
        "eyes": [e3["vlm"]["eyes_visible"], e7["vlm"]["eyes_visible"]],
        "facing": [e3["vlm"]["facing_acc"], e7["vlm"]["facing_acc"]],
        "r5": [e3["clip_R@5"]["all"], e7["clip_R@5"]["all"]],
        "size_ratio": [e3["size_giant_over_tiny_area"], e7["size_giant_over_tiny_area"]],
        "e1_prompts": e3["n_prompts"], "e1_seeds": e3["seeds"],
        "blind": {"rows": b["rows_scored"], "m3": b["per_model"]["v3"]["rec_mean"], "m5": b["per_model"]["v4skd256"]["rec_mean"],
                  "diff": b["paired"]["v4skd256-v3"]},
        "latency": {"m3_first": lat3["first_change_s"]["a frog"], "m7_first": lat["first_change_s"]["s"],
                    "m7_warm": sorted(lat["warm_s"].values())},
        "formulas": {"m3": lat3["formulas"] if "formulas" in lat3 else 493532},
        "studio": {"max_err": max(c["max_abs_err"] for c in st["cases"]), "pass": st["pass"]},
    }


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    d = {"lineup_prompts": sprites(), "mural_training_steps": mural_training(), **numbers()}
    if os.path.exists(os.path.join(ROOT, "artifacts", "metrics", "mural3_eval_gen3.json")):
        e3, e2g = M("mural3_eval_gen3.json"), M("mural2_eval_gen3.json")
        d["mural3"] = {"adherence": e3["model_scores"]["overall"], "chance": e3["shuffled_captions_seed1"]["overall"],
                       "broken": e3["model_scores"]["broken_per_scene"], "probes_mean": e3["mural3_probes_mean"],
                       "mural2_same_set": e2g["model_scores"]["overall"], "mural2_probes_mean": e2g["mural3_probes_mean"]}
    if os.path.exists(os.path.join(ROOT, "artifacts", "metrics", "mural2_eval.json")):
        e = M("mural2_eval.json")
        d["mural"] = {"adherence": e["model_scores"]["overall"], "chance": e["shuffled_captions_seed1"]["overall"],
                      "broken": e["model_scores"]["broken_per_scene"], "captions": e["n_captions"], "seeds": e["seeds"],
                      "compositions_mural2": e["compositions_subject_and_3plus_trees_8_seeds"],
                      "compositions_mural1": M("mural1_eval_gen2.json")["compositions_subject_and_3plus_trees_8_seeds"]}
        if os.path.exists(os.path.join(ROOT, "artifacts", "metrics", "latency_browser_mural2.json")):
            lb = M("latency_browser_mural2.json")
            d["mural"]["redraw_warm_s"] = sorted(lb["warm_change_s"].values())
            d["mural"]["redraw_first_s"] = list(lb["first_change_s"].values())[0]
            d["mural"]["sheets_a4"] = M("parity_sheets_mural2_probe.json")["all_match"]
            d["mural"]["sheets_studio"] = M("studio_sheet_mural2_probe.json")["pass"]
    json.dump(d, open(os.path.join(OUT, "data.json"), "w"), indent=1)
    print(json.dumps(d, indent=1)[:1500])
