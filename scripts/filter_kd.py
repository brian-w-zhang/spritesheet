"""Filtered distillation (D-70): keep the best of k teacher drawings per caption, scored by the pixel-art judge.

  uv run python scripts/filter_kd.py --kd data/build/v3/kd_v4s_b_k4.npz --judge artifacts/model/pixjudge \
      --out data/build/v3/kd_v4s_b_k4best.npz [--sheet <png>]
The input holds k consecutive draws per caption (gen_teacher_codes.py --k). Writes the kept codes + captions, and
artifacts/metrics/kd_filter_k4.json with score statistics (kept vs rejected). --sheet renders kept vs rejected for 24
captions (local only: teacher drawings are made of PixelGPT-derived patches, so the image never enters the repo).
"""
import argparse, json, os, sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from spritesheet import tokenizer as T  # noqa: E402
from spritesheet.data.v3 import OUT as V3  # noqa: E402
from spritesheet.slots import SlotCodec  # noqa: E402
from train_pixjudge import load, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kd", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--teacher", default=os.path.join(ROOT, "artifacts", "model", "v4s_b"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default=None)
    a = ap.parse_args()
    z = np.load(a.kd); meta = json.loads(str(z["meta"])); k = int(meta["k"])
    caps, codes = z["caption"], z["codes"]
    n = len(caps) // k * k; caps, codes = caps[:n], codes[:n]
    assert all((caps[i::k] == caps[0::k]).all() for i in range(k)), "draws of one caption must be consecutive"
    cfg = json.load(open(os.path.join(a.teacher, "config.json")))
    codec = SlotCodec(np.load(os.path.join(a.teacher, "patches.npy")), cfg["P"])
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net, vocab = load(a.judge, dev), T.load_vocab(os.path.join(V3, "vocab.txt"))
    sc = np.empty(n, np.float32)
    for i in range(0, n, 65536):
        g = codec.decode(codes[i:i + 65536].astype(np.int64)).astype(np.uint8)
        sc[i:i + 65536] = score(net, list(caps[i:i + 65536]), g, vocab, dev)
        print(i + len(g), flush=True)
    S = sc.reshape(-1, k); best = S.argmax(1); keep = np.arange(0, n, k) + best
    np.savez_compressed(a.out, caption=caps[keep], codes=codes[keep],
                        meta=json.dumps({**meta, "filtered_from": a.kd, "judge": a.judge, "rule": f"best of {k}"}))
    st = {"k": k, "captions": int(n // k), "kept": int(len(keep)), "score_mean_all": round(float(sc.mean()), 4),
          "score_mean_kept": round(float(S.max(1).mean()), 4), "score_mean_rejected": round(float((S.sum(1) - S.max(1)).mean() / (k - 1)), 4),
          "mean_gap_best_minus_worst": round(float((S.max(1) - S.min(1)).mean()), 4), "kept_draw_index_share": np.bincount(best, minlength=k).tolist(),
          "judge": a.judge, "source": a.kd}
    json.dump(st, open(os.path.join(ROOT, "artifacts", "metrics", "kd_filter_k4.json"), "w"), indent=1)
    print(st)
    if a.sheet:
        from PIL import Image, ImageDraw
        pal = json.load(open(os.path.join(V3, "palette.json")))["colors"]
        rgb = np.concatenate([[[217, 214, 222]], [[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in pal]]).astype(np.uint8)
        rows = np.random.default_rng(0).choice(n // k, 24, replace=False)
        C = 72; im = Image.new("RGB", (240 + k * (C + 6), 24 * (C + 6)), "white"); d = ImageDraw.Draw(im)
        for r, j in enumerate(rows):
            g = codec.decode(codes[j * k:(j + 1) * k].astype(np.int64)).astype(np.uint8)
            d.text((4, r * (C + 6) + 28), str(caps[j * k])[:34], fill="black")
            for c in range(k):
                x, y = 240 + c * (C + 6), r * (C + 6)
                im.paste(Image.fromarray(rgb[g[c]]).resize((C, C), Image.NEAREST), (x, y))
                if c == best[j]:
                    d.rectangle([x - 2, y - 2, x + C + 1, y + C + 1], outline=(45, 86, 206), width=3)
                d.text((x + 2, y + C - 12), f"{S[j, c]:.2f}", fill=(0, 0, 0))
        im.save(a.sheet); print("sheet", a.sheet)


if __name__ == "__main__":
    main()
