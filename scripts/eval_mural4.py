"""Evaluate Mural 4 (D-68) on the fixed 1,000 held-out prompts (data/raw/mural4/eval_prompts.json, never trained on).

  uv run python scripts/eval_mural4.py --model artifacts/model/mural4 [--seeds 2] [--sheets 4]

For each prompt x seed the model draws a 64x64 picture with the sheet-exact seeded noise. Scores (CLIP ViT-B/32 on
the picture shown at 224 px, text "pixel art of <prompt>"):
  clip_match     mean cosine(image, its own prompt)
  clip_shuffled  mean cosine(image, another held-out prompt): the chance level
  r_at_1 / r_at_10  retrieval: rank of the true prompt among all 1,000 for each picture
  diversity      mean pairwise distance between the seeds of one prompt (palette-index mismatch share)
Writes artifacts/metrics/<name>_eval.json and contact sheets artifacts/eval/mural4/<name>/sheet_<k>.png
(100 prompts each, all seeds), plus picks.npz with every drawing for the site export.
"""
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from spritesheet import tokenizer as T, reference_p as RP, evaluate as E  # noqa: E402
from spritesheet.patchgpt import PatchGPT, sample_guided_kv  # noqa: E402


def load(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    wv = np.load(os.path.join(ROOT, "data", "build", "v3", "wordvec.npy"))
    net = PatchGPT(cfg, wv)
    net.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cpu"))
    net.emb_noise = 0.0
    D = np.load(os.path.join(d, "patches.npy"))
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in json.load(open(os.path.join(d, "palette.json")))["colors"]], np.uint8)
    return net.eval(), cfg, T.load_vocab(os.path.join(d, "vocab.txt")), D, pal


@torch.no_grad()
def draw(net, cfg, vocab, prompts, seed, tau, dev, bs=100):
    out = []
    for i in range(0, len(prompts), bs):
        ids = torch.tensor([T.encode(p, vocab) for p in prompts[i:i + bs]], device=dev)
        noise = torch.tensor(np.stack([RP.gumbel(seed, cfg["T"], cfg["Kp"])] * len(ids)), dtype=torch.float32, device=dev)
        out.append(sample_guided_kv(net, None, ids, noise, 0.0, tau).cpu().numpy())
    return np.concatenate(out)


def render(codes, D, pal, S, P):
    g = S // P
    x = D[codes].reshape(len(codes), g, g, P, P).transpose(0, 1, 3, 2, 4).reshape(len(codes), S, S)
    return x, pal[x - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--sheets", type=int, default=4, help="contact sheets of 100 prompts to write")
    ap.add_argument("--tau", type=float, default=None)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net, cfg, vocab, D, pal = load(a.model)
    net = net.to(dev)
    tau = a.tau or cfg.get("tau") or 0.9
    S, P = cfg["N"], cfg["P"]
    prompts = json.load(open(os.path.join(ROOT, "data", "raw", "mural4", "eval_prompts.json")))
    codes = np.stack([draw(net, cfg, vocab, prompts, s, tau, dev) for s in range(1, a.seeds + 1)], 1)   # [N, seeds, T]
    cls, rgb = render(codes.reshape(-1, codes.shape[-1]), D, pal, S, P)
    cls, rgb = cls.reshape(len(prompts), a.seeds, S, S), rgb.reshape(len(prompts), a.seeds, S, S, 3)
    clip = E.Clip()
    te = clip.txt([f"pixel art of {p}" for p in prompts])                                     # [N, d]
    ie = clip.img([x for x in rgb.reshape(-1, S, S, 3)]).reshape(len(prompts), a.seeds, -1)   # [N, s, d]
    sim = torch.einsum("nsd,md->nsm", ie, te)                                                 # [N, s, N]
    n = len(prompts)
    match = sim[torch.arange(n), :, torch.arange(n)]                                          # [N, s]
    shuf = sim[torch.arange(n), :, (torch.arange(n) + 1) % n]
    rank = (sim > match[..., None]).sum(-1)                                                   # 0 = best
    div = float(np.mean([(cls[i, 0] != cls[i, 1]).mean() for i in range(n)])) if a.seeds > 1 else None
    name = os.path.basename(a.model.rstrip("/"))
    res = {"model": name, "prompts": n, "seeds": a.seeds, "tau": tau, "size": S, "patch": P,
           "clip_match": round(float(match.mean()), 4), "clip_shuffled": round(float(shuf.mean()), 4),
           "r_at_1": round(float((rank < 1).float().mean()), 4), "r_at_10": round(float((rank < 10).float().mean()), 4),
           "chance_r_at_10": round(10 / n, 4), "seed_diversity": round(div, 4) if div is not None else None,
           "note": "CLIP ViT-B/32 on 64x64 drawings upscaled to 224 (nearest); held-out prompts from teacher.py seed 999"}
    json.dump(res, open(os.path.join(ROOT, "artifacts", "metrics", f"{name}_eval.json"), "w"), indent=1)
    print(res, flush=True)
    out = os.path.join(ROOT, "artifacts", "eval", "mural4", name)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "drawings.npz"), cls=cls.astype(np.uint8), prompts=np.array(prompts))
    cell = S * 2 + 4
    for k in range(min(a.sheets, n // 100)):
        cols = 5
        sheet = Image.new("RGB", (cols * (a.seeds * cell + 12), 20 * (cell + 18)), "white")
        d = ImageDraw.Draw(sheet)
        for j in range(100):
            i = k * 100 + j
            x0, y0 = (j % cols) * (a.seeds * cell + 12), (j // cols) * (cell + 18)
            d.text((x0 + 2, y0 + 2), prompts[i][:40], fill=(60, 60, 60))
            for s in range(a.seeds):
                sheet.paste(Image.fromarray(rgb[i, s]).resize((S * 2, S * 2), Image.NEAREST), (x0 + s * cell, y0 + 16))
        sheet.save(os.path.join(out, f"sheet_{k}.png"))


if __name__ == "__main__":
    main()
