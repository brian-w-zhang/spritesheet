"""Sequence-level distillation data for the grouped (parallel) PatchGPT: sample patch codes from the causal teacher.

uv run python scripts/gen_teacher_codes.py --teacher artifacts/model/v3p_a --n 200000 --tau 0.8 --out data/build/v3/kd_v3p_a.npz
Captions come from the training stream (Sampler3, same augmentation as training). The teacher's sample is a single
coherent drawing per (caption, noise), which removes most of the multimodality that parallel decoding cannot model
(the standard fix for non-autoregressive models). The npz holds captions and code grids only (no images); it stays in
data/build/ (gitignored) anyway, because the codes encode PixelGPT-derived patches.
"""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from spritesheet import tokenizer as T  # noqa: E402
from spritesheet.data.v3 import OUT as V3, Sampler3  # noqa: E402
from spritesheet.patchgpt import PatchGPT, UPatchGPT, sample_guided, sample_guided_kv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--p-short", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--unet", default=None, help="causal unconditional prior: guided teacher samples (guidance distillation)")
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--trunc", type=float, default=None, help="foreground min-p truncation (patchgpt.pick)")
    ap.add_argument("--no-kv", action="store_true", help="old uncached sampler (the KV sampler gives identical codes: "
                    "256/256 sequences on v4s_b + v4s_u48, docs/09; 3.7x faster)")
    ap.add_argument("--k", type=int, default=1, help="draws per caption (filtered distillation: keep the best of k later)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = os.environ.get("SPRITESHEET_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = json.load(open(os.path.join(a.teacher, "config.json")))
    net = PatchGPT(cfg, np.load(os.path.join(V3, "wordvec.npy"))).to(dev)
    net.load_state_dict(torch.load(os.path.join(a.teacher, "model.pt"), map_location=dev))
    net.eval()
    unet = None
    if a.unet:
        unet = UPatchGPT(json.load(open(os.path.join(a.unet, "config.json")))).to(dev)
        unet.load_state_dict(torch.load(os.path.join(a.unet, "model.pt"), map_location=dev))
        unet.eval()
    allow = None
    if cfg.get("slots"):   # v4 slot model: palette tokens first, then shape tokens (D-57)
        S, Ks = cfg["slots"], cfg["Ks"]
        allow = torch.zeros(cfg["T"], cfg["Kp"], dtype=torch.bool, device=dev)
        allow[:S, Ks:] = True
        allow[S:, :Ks] = True
    vocab = T.load_vocab(os.path.join(V3, "vocab.txt"))
    s = Sampler3("train", seed=a.seed, p_short=a.p_short)
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    caps, codes, t0 = [], [], time.time()
    while len(caps) < a.n:
        c, _ = s.batch(a.batch // a.k)
        c = [x for x in c for _ in range(a.k)]   # k consecutive draws of the same caption, different noise
        ids = torch.tensor([T.encode(x, vocab) for x in c], device=dev)
        u = torch.rand(len(c), cfg["T"], cfg["Kp"], generator=g).clamp(1e-9, 1 - 1e-9)
        noise = (-torch.log(-torch.log(u))).to(dev)
        codes.append((sample_guided if a.no_kv else sample_guided_kv)(net, unet, ids, noise, a.guidance, a.tau, a.trunc, allow=allow).cpu().numpy().astype(np.int16))
        caps += c
        if len(caps) % (a.batch * 20) < len(c):
            print(len(caps), f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, caption=np.array(caps[: a.n]), codes=np.concatenate(codes)[: a.n],
                        meta=json.dumps({"teacher": a.teacher, "tau": a.tau, "n": a.n, "p_short": a.p_short, "unet": a.unet,
                                         "guidance": a.guidance, "trunc": a.trunc, "seed": a.seed, "k": a.k}))
    print("wrote", a.out, a.n, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
