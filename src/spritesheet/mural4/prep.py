"""Mural 4 data prep (D-68): public-domain artworks → pixel art → a learned patch vocabulary → token grids + captions.

  uv run python -m spritesheet.mural4.prep [--size 72 --patch 6 --colors 48 --codes 1024]

1. Pixel art: centre-crop each thumbnail to a square, shrink it to SIZE x SIZE (area filter) and map every pixel to the
   nearest of COLORS palette colours (no dithering), the palette being k-means over pixels of the whole set.
2. Vocabulary: k-means over all PATCH x PATCH patches (RGB) → CODES patches, each snapped to the palette. These are
   Mural 4's "tiles": learned, abstract pieces (a bit of sky gradient, a ridge edge, foliage), not hand-drawn objects.
3. Tokens: each image becomes a (SIZE/PATCH)^2 grid of nearest codes, plus its horizontal mirror.
4. Captions: built from the museum's own metadata (title, subjects, terms, style), words kept only if in our vocab.
Writes data/build/mirage/: data.npz (codes, captions, split, ids), dict.npy [CODES, PATCH*PATCH] class ids,
palette.json, prep.json (reconstruction error, counts). data/build is gitignored.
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
STOP = {"of", "the", "a", "an", "and", "in", "on", "with", "at", "by", "from", "to", "for", "or", "no", "art",
        "culture", "style", "asian", "american", "european", "work", "untitled", "series", "plate", "number"}


def kmeans(x, k, iters=25, seed=0):
    """x [N, D] float32 → centroids [k, D] (k-means++-lite init, on the GPU in chunks)."""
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


def caption_words(r, vocab):
    """Several captions per artwork from its metadata; every word must be in our vocabulary."""
    clean = lambda s: [w for w in re.sub(r"[^a-z ]", " ", (s or "").lower()).split() if w in vocab and w not in STOP]
    title = clean(re.split(r"[,(:;]", r.get("title") or "")[0])
    subj = [w for t in (r.get("subject_titles") or []) for w in clean(t)]
    terms = [w for t in (r.get("term_titles") or []) + (r.get("classification_titles") or []) for w in clean(t)]
    style = [w for t in (r.get("style_titles") or []) for w in clean(t)]
    dedup = lambda ws: list(dict.fromkeys(ws))
    caps = []
    if title:
        caps.append(dedup(title)[:8])
    if subj:
        caps.append(dedup(subj)[:6] + dedup(style)[:2])
    if title and (subj or terms):
        caps.append(dedup(title[:6] + (subj or terms)[:4])[:10])
    if terms:
        caps.append(dedup(terms)[:6])
    caps = [" ".join(c[:T.L]) for c in caps if c]
    return list(dict.fromkeys(caps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=72)
    ap.add_argument("--patch", type=int, default=6)
    ap.add_argument("--colors", type=int, default=48)
    ap.add_argument("--codes", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    S, P = a.size, a.patch
    g = S // P
    vocab = T.load_vocab(os.path.join(ROOT, "data", "build", "v3", "vocab.txt"))
    meta = {}
    for line in open(os.path.join(RAW, "meta.jsonl")):
        r = json.loads(line)
        meta[r["id"]] = r
    files = sorted(f for f in os.listdir(os.path.join(RAW, "img")) if f.endswith(".jpg"))
    if a.limit:
        files = files[:a.limit]
    ims, ids, caps = [], [], []
    for f in files:
        r = meta.get(int(f[:-4]))
        if r is None:
            continue
        c = caption_words(r, vocab)
        if not c:
            continue
        try:
            ims.append(square(os.path.join(RAW, "img", f), S))
        except Exception:  # noqa: BLE001
            continue
        ids.append(r["id"]); caps.append(c)
    X = np.stack(ims)                                             # [N, S, S, 3]
    print("images", len(X), flush=True)
    rng = np.random.default_rng(0)
    pix = X.reshape(-1, 3)[rng.choice(X.shape[0] * S * S, 2_000_000, replace=False)]
    pal = kmeans(pix, a.colors)                                   # [C, 3]
    pal = pal[np.argsort(pal.sum(1))]                             # dark → light
    Q = assign(X.reshape(-1, 3), pal).cpu().numpy().reshape(len(X), S, S)   # palette ids
    Q = np.concatenate([Q, Q[:, :, ::-1]])                        # + mirrors
    split = np.array([0 if (i * 2654435761) % 20 else 1 for i in ids] * 2)     # 5% held out (by artwork)
    capsall = caps + caps
    patches = Q.reshape(-1, g, P, g, P).transpose(0, 1, 3, 2, 4).reshape(-1, P * P)       # [N*g*g, P*P] ids
    rgbp = pal[patches].reshape(len(patches), -1)
    sub = rgbp[rng.choice(len(rgbp), min(len(rgbp), 1_500_000), replace=False)]
    cent = kmeans(sub, a.codes)
    D = assign(cent.reshape(-1, 3), pal).cpu().numpy().reshape(a.codes, P * P)    # snap to palette
    Drgb = pal[D].reshape(a.codes, -1)
    codes = assign(rgbp, Drgb).cpu().numpy().reshape(len(Q), g * g)
    err = float(np.abs(pal[D[codes].reshape(len(Q), g, g, P, P).transpose(0, 1, 3, 2, 4).reshape(len(Q), S, S)]
                       - pal[Q]).mean())
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "data.npz"), codes=codes.astype(np.int16), split=split,
                        ids=np.array(ids * 2), mirror=np.repeat([0, 1], len(ids)), q=Q.astype(np.uint8))
    json.dump(capsall, open(os.path.join(a.out, "captions.json"), "w"))
    np.save(os.path.join(a.out, "dict.npy"), D.astype(np.int64))
    hexes = ["#%02x%02x%02x" % tuple(int(round(v)) for v in np.clip(c, 0, 255)) for c in pal]
    json.dump({"colors": hexes}, open(os.path.join(a.out, "palette.json"), "w"))
    info = {"images": len(ids), "with_mirrors": len(Q), "size": S, "patch": P, "grid": g, "colors": a.colors,
            "codes": a.codes, "recon_mean_abs_rgb_error": round(err, 2),
            "used_codes": int(len(np.unique(codes))), "held_out": int(split.sum()),
            "captions_per_image": round(float(np.mean([len(c) for c in caps])), 2)}
    json.dump(info, open(os.path.join(a.out, "prep.json"), "w"), indent=1)
    print(info, flush=True)


if __name__ == "__main__":
    main()
