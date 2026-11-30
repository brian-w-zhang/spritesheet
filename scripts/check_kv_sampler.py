"""KV-cached teacher sampler == uncached sampler? (codes identical, speed). Writes artifacts/metrics/kv_sampler_check.json.
  uv run python scripts/check_kv_sampler.py"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, "src")
import numpy as np, torch
from spritesheet import tokenizer as T
from spritesheet.data.v3 import OUT as V3, Sampler3
from spritesheet.patchgpt import PatchGPT, UPatchGPT, sample_guided, sample_guided_kv
dev = "mps"
tdir = "artifacts/model/v4s_b"
cfg = json.load(open(f"{tdir}/config.json"))
net = PatchGPT(cfg, np.load(os.path.join(V3, "wordvec.npy"))).to(dev); net.load_state_dict(torch.load(f"{tdir}/model.pt", map_location=dev)); net.eval()
unet = UPatchGPT(json.load(open("artifacts/model/v4s_u48/config.json"))).to(dev); unet.load_state_dict(torch.load("artifacts/model/v4s_u48/model.pt", map_location=dev)); unet.eval()
S, Ks = cfg["slots"], cfg["Ks"]
allow = torch.zeros(cfg["T"], cfg["Kp"], dtype=torch.bool, device=dev); allow[:S, Ks:] = True; allow[S:, :Ks] = True
vocab = T.load_vocab(os.path.join(V3, "vocab.txt"))
c, _ = Sampler3("train", seed=3, p_short=0.3).batch(256)
ids = torch.tensor([T.encode(x, vocab) for x in c], device=dev)
g = torch.Generator().manual_seed(0)
u = torch.rand(len(c), cfg["T"], cfg["Kp"], generator=g).clamp(1e-9, 1 - 1e-9); noise = (-torch.log(-torch.log(u))).to(dev)
with torch.no_grad():
    for f in (sample_guided, sample_guided_kv):   # warm-up
        f(net, unet, ids[:8], noise[:8], 0.75, 0.8, None, allow=allow)
    torch.mps.synchronize(); t0 = time.time(); a = sample_guided(net, unet, ids, noise, 0.75, 0.8, None, allow=allow).cpu(); t1 = time.time()
    b = sample_guided_kv(net, unet, ids, noise, 0.75, 0.8, None, allow=allow).cpu(); t2 = time.time()
same_seq = (a == b).all(1).float().mean().item(); same_tok = (a == b).float().mean().item()
first = [(int((a[i] != b[i]).nonzero()[0]) if (a[i] != b[i]).any() else None) for i in range(len(a))]
res = ({"batch": len(c), "uncached_s": round(t1 - t0, 2), "kv_s": round(t2 - t1, 2), "speedup": round((t1 - t0) / (t2 - t1), 1),
                  "identical_sequences": same_seq, "identical_tokens": same_tok,
                  "first_divergence_positions": sorted(x for x in first if x is not None)[:20]})
res.update(what="sample_guided_kv vs sample_guided: v4s_b + v4s_u48, guidance 0.75, tau 0.8, 256 training captions (Sampler3 seed 3), noise seed 0", device=dev, time=time.strftime("%Y-%m-%d %H:%M"))
json.dump(res, open("artifacts/metrics/kv_sampler_check.json", "w"), indent=1)
print(json.dumps(res))
