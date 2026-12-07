"""Train Mural 4 (D-68): the same PatchGPT as Mosaic and Mural 1-3, over a 16x16 grid of learned 4x4 patches
(64x64 pixel art), on CC0 art + teacher drawings prepared by mural4.prep. Saves a model dir in the layout
scripts/export_v3p.py and Pixcell expect (config.json, model.pt, patches.npy 1-based, palette.json, vocab.txt).

  uv run python -m spritesheet.mural4.train --steps 12000 --out artifacts/model/mural4
"""
import argparse, json, os, shutil, time

import numpy as np
import torch
import torch.nn.functional as F

from .. import tokenizer as T
from .. import reference_p as RP
from ..patchgpt import PatchGPT, sample_guided_kv
from ..train_v3 import ROOT
from ..data.v3 import OUT as V3
from .prep import OUT as BUILD

SNAP = ["a fox in a snowy forest", "a city street at night", "a bowl of ramen", "an astronaut on the moon",
        "a castle on a hill at sunset", "a portrait of a woman", "a lighthouse by the sea", "a vase of flowers",
        "a dragon", "mountains at dawn", "a cozy library", "a whale in space"]


def render(codes, D, pal, S, P):
    g = S // P
    x = D[codes].reshape(len(codes), g, g, P, P).transpose(0, 1, 3, 2, 4).reshape(len(codes), S, S)
    return pal[x - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--cfg", default='{"dm":192,"H":6,"mlp":512,"layers":6}')
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--teacher-weight", type=float, default=0.5, help="share of each batch drawn from teacher pictures")
    ap.add_argument("--data", default=BUILD)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    B = a.data
    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    z = np.load(os.path.join(B, "data.npz"))
    caps = json.load(open(os.path.join(B, "captions.json")))
    D = np.load(os.path.join(B, "dict.npy")) + 1                       # 1-based classes, like Mural
    pal_hex = json.load(open(os.path.join(B, "palette.json")))["colors"]
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in pal_hex], np.uint8)
    info = json.load(open(os.path.join(B, "prep.json")))
    S, P = info["size"], info["patch"]
    codes, split, src = z["codes"].astype(np.int64), z["split"], z["src"]
    vocab = T.load_vocab(os.path.join(V3, "vocab.txt"))
    wv = np.load(os.path.join(V3, "wordvec.npy"))
    Tn, Kp = codes.shape[1], len(D)
    cfg = {"model": "v3p", "slots": 0, "N": S, "L": T.L, "T": Tn, "Kp": Kp, "P": P, "K": len(pal_hex),
           "d": int(wv.shape[1]), "family": "mural4", **json.loads(a.cfg)}
    net = PatchGPT(cfg, wv).to(dev)
    net.emb_noise = 0.1
    enc = {}
    ids_of = lambda c: enc.setdefault(c, T.encode(c, vocab))
    tr = {s: np.where((split == 0) & (src == s))[0] for s in (0, 1)}
    va = np.where(split == 1)[0][:384]
    rng = np.random.default_rng(1)
    v_ids = torch.tensor([ids_of(caps[i][0]) for i in va], device=dev)
    v_codes = torch.as_tensor(codes[va], device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.03)
    name = os.path.basename(a.out.rstrip("/"))
    run_dir = os.path.join(ROOT, "artifacts", "runs", name)
    os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"name": name, "family": "mural4", "args": vars(a), "cfg": cfg, "prep": info,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    live = open(os.path.join(run_dir, "train_log.jsonl"), "w")
    snap_ids = torch.tensor([ids_of(p) for p in SNAP], device=dev)
    snap_noise = torch.tensor(np.stack([RP.gumbel(1, Tn, Kp)] * len(SNAP)), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def validate():
        net.eval()
        nll = acc = 0.0
        for i in range(0, len(va), 64):
            lg = net.logits(v_ids[i:i + 64], v_codes[i:i + 64])
            nll += F.cross_entropy(lg.flatten(0, 1), v_codes[i:i + 64].flatten(), reduction="sum").item()
            acc += (lg.argmax(-1) == v_codes[i:i + 64]).float().sum().item()
        net.train()
        return {"val_nll": round(nll / v_codes.numel(), 4), "val_tok_acc": round(acc / v_codes.numel(), 4)}

    @torch.no_grad()
    def snapshot(step):
        from PIL import Image
        net.eval()
        c = sample_guided_kv(net, None, snap_ids, snap_noise, 0.0, a.tau).cpu().numpy()
        net.train()
        ims = [np.pad(x, ((2, 2), (2, 2), (0, 0)), constant_values=255) for x in render(c, D, pal, S, P)]
        img = np.concatenate([np.concatenate(ims[k:k + 6], 1) for k in (0, 6)], 0)
        Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(
            os.path.join(run_dir, "snapshots", f"step_{step:06d}.png"))

    log, t0 = [], time.time()
    nt = int(round(a.batch * a.teacher_weight)) if len(tr[1]) else 0
    for step in range(1, a.steps + 1):
        idx = np.concatenate([rng.choice(tr[0], a.batch - nt), rng.choice(tr[1], nt)]) if nt else rng.choice(tr[0], a.batch)
        ids = torch.tensor([ids_of(caps[i][rng.integers(len(caps[i]))]) for i in idx], device=dev)
        cb = torch.as_tensor(codes[idx], device=dev)
        loss = F.cross_entropy(net.logits(ids, cb).flatten(0, 1), cb.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == 1:
            rec = {"step": step, "loss": round(loss.item(), 4), "s": round(time.time() - t0, 1)}
            if step % 1000 == 0 or step == 1:
                rec.update(validate())
            log.append(rec)
            print(json.dumps(rec), flush=True)
            live.write(json.dumps(rec) + "\n")
            live.flush()
        if step % 2000 == 0 or step == 1:
            snapshot(step)
    net = net.cpu().eval()
    cfg_out = dict(cfg, steps=a.steps, tau=a.tau, train_seconds=round(time.time() - t0, 1),
                   params=int(sum(p.numel() for p in net.parameters())), final_log=log[-1])
    json.dump(cfg_out, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"))
    torch.save(net.state_dict(), os.path.join(a.out, "model.pt"))
    np.save(os.path.join(a.out, "patches.npy"), D)
    json.dump({"colors": pal_hex}, open(os.path.join(a.out, "palette.json"), "w"))
    shutil.copy(os.path.join(V3, "vocab.txt"), os.path.join(a.out, "vocab.txt"))
    for f in ("config.json", "train_log.json"):
        shutil.copy(os.path.join(a.out, f), os.path.join(run_dir, f))
    print("saved", a.out, cfg_out["params"], "params", flush=True)


if __name__ == "__main__":
    main()
