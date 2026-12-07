"""Mural 4 data prep (D-68): pictures → pixel art → a learned patch vocabulary → token grids + captions.

  uv run python -m spritesheet.mural4.prep [--size 64 --patch 4 --colors 64 --codes 1024]

Sources (data/raw/mural4/, never committed):
  art      CC0 public-domain artworks (Cleveland Museum of Art), captions from the museum's metadata
  teacher  SD-Turbo drawings of "pixel art of <prompt>", captioned with <prompt>
Steps:
  1. Pixel art: centre-crop to a square, shrink to SIZE x SIZE (area filter), map every pixel to the nearest of
     COLORS palette colours (no dithering); the palette is k-means over pixels of the whole set.
  2. Vocabulary: k-means over all PATCH x PATCH patches (RGB) → CODES patches, each snapped to the palette.
     scripts/mural4_tokenizer_test.py measured why PATCH = 4: 8x8 patches lose too much detail (error 17 vs 12.7).
  3. Tokens: each picture becomes a (SIZE/PATCH)^2 grid of nearest codes (+ a mirrored copy).
Writes data/build/mural4/: data.npz (codes, split, src), captions.json (list of caption lists), dict.npy
[CODES, PATCH*PATCH] palette ids, palette.json, prep.json (counts, reconstruction error).
"""
import argparse, json, os, re

import numpy as np
import torch
from PIL import Image

from .. import tokenizer as T
from ..train_v3 import ROOT

RAW = os.path.join(ROOT, "data", "raw", "mural4")
OUT = os.path.join(ROOT, "data", "build", "mural4")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
STOP = {"of", "the", "a", "an", "and", "in", "on", "with", "at", "by", "from", "to", "for", "or", "no", "his", "her",
        "untitled", "series", "plate", "number", "study", "no", "c", "ca", "possibly", "probably", "after"}


def kmeans(x, k, iters=25, seed=0):
    """x [N, D] float32 → centroids [k, D], on the GPU in chunks."""
    g = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32, device=DEV)
    c = x[torch.randperm(len(x), generator=g)[:k].to(DEV)].clone()
    for _ in range(iters):
        idx = assign(x, c)
        s = torch.zeros_like(c).index_add_(0, idx, x)
        n = torch.bincount(idx, minlength=k).float()[:, None]
        empty = n[:, 0] == 0
        c = torch.where(empty[:, None], x[torch.randint(len(x), (k,), generator=g).to(DEV)], s / n.clamp(min=1))
    return c.cpu().numpy()


def assign(x, c, bs=None):
    bs = bs or max(1024, 2 ** 25 // len(c))          # keep each distance block near 128 MB
    x = torch.as_tensor(x, dtype=torch.float32, device=DEV)
    c = torch.as_tensor(c, dtype=torch.float32, device=DEV)
    cc = (c * c).sum(1)
    return torch.cat([((cc[None] - 2 * x[i:i + bs] @ c.T)).argmin(1) for i in range(0, len(x), bs)])


def square(path, size):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.BOX), np.float32)


def words(s, vocab):
    return [w for w in re.sub(r"[^a-z ]", " ", (s or "").lower()).split() if w in vocab and w not in STOP]


def art_captions(r, vocab):
    """Several captions per artwork from its metadata: title, type + technique, first description sentence."""
    title = words(re.split(r"[,(:;]", r.get("title") or "")[0], vocab)
    kind = words(f"{r.get('type') or ''} {r.get('technique') or ''}", vocab)
    desc = words(re.split(r"(?<=[.!?])\s", r.get("description") or "")[0], vocab)
    dedup = lambda ws: list(dict.fromkeys(ws))
    caps = [dedup(title)[:8], dedup(title[:7] + kind[:3])[:10], dedup(desc)[:10], dedup(kind + title)[:8]]
    caps = [" ".join(c[:T.L]) for c in caps if len(c) >= 2]
    return list(dict.fromkeys(caps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--colors", type=int, default=64)
    ap.add_argument("--codes", type=int, default=1024)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    S, P = a.size, a.patch
    g = S // P
    vocab = T.load_vocab(os.path.join(ROOT, "data", "build", "v3", "vocab.txt"))
    ims, caps, src = [], [], []
    meta = {}
    for line in open(os.path.join(RAW, "cma_meta.jsonl")):
        r = json.loads(line)
        meta[r["id"]] = r
    for f in sorted(os.listdir(os.path.join(RAW, "img"))):
        r = meta.get(int(f.split(".")[0]))
        c = art_captions(r, vocab) if r else []
        if c:
            ims.append(square(os.path.join(RAW, "img", f), S)); caps.append(c); src.append(0)
    n_art = len(ims)
    for line in open(os.path.join(RAW, "teacher.jsonl")):
        t = json.loads(line)
        p = os.path.join(RAW, "teacher", f"{t['i']}.png")
        if os.path.exists(p):
            ims.append(square(p, S)); caps.append([t["prompt"]]); src.append(1)
    X = np.stack(ims)
    print("pictures", len(X), "art", n_art, "teacher", len(X) - n_art, flush=True)
    rng = np.random.default_rng(0)
    pix = X.reshape(-1, 3)[rng.choice(X.shape[0] * S * S, min(X.shape[0] * S * S, 3_000_000), replace=False)]
    pal = kmeans(pix, a.colors)
    pal = pal[np.argsort(pal.sum(1))]                                         # dark → light
    Q = assign(X.reshape(-1, 3), pal).cpu().numpy().reshape(len(X), S, S)      # palette ids
    patches = Q.reshape(-1, g, P, g, P).transpose(0, 1, 3, 2, 4).reshape(-1, P * P)
    rgbp = pal[patches].reshape(len(patches), -1)
    cent = kmeans(rgbp[rng.choice(len(rgbp), min(len(rgbp), 1_500_000), replace=False)], a.codes)
    D = assign(cent.reshape(-1, 3), pal).cpu().numpy().reshape(a.codes, P * P)
    Drgb = pal[D].reshape(a.codes, -1)
    Qm = Q[:, :, ::-1]
    codes, err = [], []
    for q in (Q, Qm):
        pp = pal[q.reshape(-1, g, P, g, P).transpose(0, 1, 3, 2, 4).reshape(-1, P * P)].reshape(-1, P * P * 3)
        c = assign(pp, Drgb).cpu().numpy().reshape(len(q), g * g)
        codes.append(c)
    rec = pal[D[codes[0]].reshape(len(Q), g, g, P, P).transpose(0, 1, 3, 2, 4).reshape(len(Q), S, S)]
    err = float(np.abs(rec - X).mean())
    split = (np.arange(len(X)) * 2654435761 % 50 == 0).astype(np.int8)          # 2% held out
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "data.npz"), codes=np.concatenate(codes).astype(np.int16),
                        split=np.concatenate([split, split]), src=np.array(src * 2, np.int8),
                        mirror=np.repeat([0, 1], len(X)).astype(np.int8))
    json.dump(caps + caps, open(os.path.join(a.out, "captions.json"), "w"))
    np.save(os.path.join(a.out, "dict.npy"), D.astype(np.int64))
    hexes = ["#%02x%02x%02x" % tuple(int(round(v)) for v in np.clip(c, 0, 255)) for c in pal]
    json.dump({"colors": hexes}, open(os.path.join(a.out, "palette.json"), "w"))
    info = {"pictures": len(X), "art": n_art, "teacher": len(X) - n_art, "with_mirrors": 2 * len(X), "size": S,
            "patch": P, "grid": g, "colors": a.colors, "codes": a.codes, "recon_mean_abs_rgb_error": round(err, 2),
            "used_codes": int(len(np.unique(codes[0]))), "held_out_pictures": int(split.sum())}
    json.dump(info, open(os.path.join(a.out, "prep.json"), "w"), indent=1)
    print(info, flush=True)


if __name__ == "__main__":
    main()
