"""Mural 4 tokenizer comparison (D-68): how well can each token scheme rebuild real pictures? This is the ceiling it
sets on the model before any training.

  uv run python scripts/mural4_tokenizer_test.py [--n 1500]

Images: art thumbnails + teacher drawings from data/raw/mural4, centre-cropped and shrunk to 128x128 (area filter).
Every scheme draws a 16x16 grid of 8x8 patches (256 tokens) and maps pixels to a 64-colour global palette:
  palette64      the picture mapped to the palette, no patch limit (upper bound of the pixel-art look)
  plain-1024     each patch = one of 1,024 fixed colour patches (k-means), as Mural 1-3 / Mosaic 3
  plain-4096     the same with 4,096 patches
  slots8-1024    Mosaic 4 style: each picture picks 8 palette colours (sorted dark to light); each patch = one of
                 1,024 colour-free shapes over those 8 slots (k-means on slot-rank patterns)
Reports mean absolute RGB error (0-255) on held-out pictures; writes artifacts/metrics/mural4_tokenizer.json and a
side-by-side figure artifacts/figures/mural4_tokenizer.png.
"""
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from spritesheet.mural4.prep import kmeans, assign, square  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw", "mural4")
S, P, G = 128, 8, 16


def setup(size, patch):
    global S, P, G
    S, P, G = size, patch, size // patch


def load(n):
    files = [os.path.join(RAW, "img", f) for f in sorted(os.listdir(os.path.join(RAW, "img")))][: n // 2]
    files += [os.path.join(RAW, "teacher", f) for f in sorted(os.listdir(os.path.join(RAW, "teacher")))][: n // 2]
    return np.stack([square(f, S) for f in files])


def patches(x):            # [N, S, S, C] -> [N*G*G, P*P*C]
    N, C = len(x), x.shape[-1]
    return x.reshape(N, G, P, G, P, C).transpose(0, 1, 3, 2, 4, 5).reshape(N * G * G, P * P * C)


def unpatch(p, N, C=3):
    return p.reshape(N, G, G, P, P, C).transpose(0, 1, 3, 2, 4, 5).reshape(N, S, S, C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--plain-only", action="store_true")
    a = ap.parse_args()
    setup(a.size, a.patch)
    X = load(a.n)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    tr, te = X[idx[: int(len(X) * 0.85)]], X[idx[int(len(X) * 0.85):]]
    pal = kmeans(tr.reshape(-1, 3)[rng.choice(tr.size // 3, 1_500_000, replace=False)], 64)
    pal = pal[np.argsort(pal.sum(1))]
    q = lambda x: pal[assign(x.reshape(-1, 3), pal).cpu().numpy()].reshape(x.shape)
    Qtr, Qte = q(tr), q(te)
    res, recon = {}, {"original": te, "palette64": Qte}
    err = lambda y: round(float(np.abs(y - te).mean()), 2)
    res["palette64"] = err(Qte)
    ptr = patches(Qtr)
    for K in ((1024, 4096) if not a.plain_only else (1024, 2048)):
        sub = ptr[rng.choice(len(ptr), min(len(ptr), 400_000), replace=False)]
        D = kmeans(sub, K, iters=20)
        D = pal[assign(D.reshape(-1, 3), pal).cpu().numpy()].reshape(K, -1)          # snap to palette
        pte = patches(Qte)
        y = unpatch(D[assign(pte, D).cpu().numpy()], len(te))
        res[f"plain-{K}"] = err(y)
        recon[f"plain-{K}"] = y

    if a.plain_only:
        res["n_train"], res["n_test"], res["size"], res["patch"] = int(len(tr)), int(len(te)), S, P
        out = os.path.join(ROOT, "artifacts", "metrics", f"mural4_tokenizer_{S}_{P}.json")
        json.dump(res, open(out, "w"), indent=1)
        print(res)
        return
    # slots: per picture 8 colours (k-means within the picture, snapped to the palette, sorted dark->light)
    def slot_codes(x):
        out_pal, out_idx = [], []
        for im in x:
            c = kmeans(im.reshape(-1, 3), 8, iters=10)
            c = pal[assign(c, pal).cpu().numpy()]
            c = c[np.argsort(c.sum(1))]
            out_pal.append(c)
            out_idx.append(assign(im.reshape(-1, 3), c).cpu().numpy().reshape(S, S))
        return np.stack(out_pal), np.stack(out_idx)
    ptr_pal, ptr_idx = slot_codes(tr[:600])
    pte_pal, pte_idx = slot_codes(te)
    sh_tr = patches(ptr_idx[..., None].astype(np.float32))                             # slot-rank patterns
    Dsh = np.clip(np.rint(kmeans(sh_tr, 1024, iters=20)), 0, 7)
    sh_te = patches(pte_idx[..., None].astype(np.float32))
    codes = assign(sh_te, Dsh).cpu().numpy()
    ranks = unpatch(Dsh[codes], len(te), 1)[..., 0].astype(int)
    y = np.stack([pte_pal[i][ranks[i]] for i in range(len(te))])
    res["slots8-1024"] = err(y)
    recon["slots8-1024"] = y
    res["n_train"], res["n_test"] = int(len(tr)), int(len(te))
    res["note"] = "mean absolute RGB error (0-255) on held-out pictures at 128x128; lower is better"
    json.dump(res, open(os.path.join(ROOT, "artifacts", "metrics", "mural4_tokenizer.json"), "w"), indent=1)
    print(res)
    keys = list(recon)
    rows = [np.concatenate([np.pad(recon[k][i], ((2, 2), (2, 2), (0, 0)), constant_values=255) for k in keys], 1)
            for i in range(0, min(len(te), 6))]
    im = np.concatenate(rows, 0).clip(0, 255).astype(np.uint8)
    Image.fromarray(im).resize((im.shape[1] * 2, im.shape[0] * 2), Image.NEAREST).save(
        os.path.join(ROOT, "artifacts", "figures", "mural4_tokenizer.png"))
    print("columns:", keys)


if __name__ == "__main__":
    main()
