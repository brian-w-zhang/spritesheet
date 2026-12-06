"""Train Mural (D-66): the PatchGPT architecture (spritesheet.patchgpt) over 12x12 tile tokens from the Mural tile
set, on procedurally generated captioned scenes (mural.scene, fresh every batch). Writes the model dir in the same
layout as train_patchgpt, plus a Pixcell export (weights.npz) and an adherence eval.

uv run python -m spritesheet.mural.train_mural --steps 30000 --out artifacts/model/mural1
"""
import argparse, json, os, time

import numpy as np
import torch
import torch.nn.functional as F

from .. import tokenizer as T
from .. import reference_p as RP
from ..patchgpt import PatchGPT, UPatchGPT, sample_guided
from ..train_v3 import ROOT
from ..data.v3 import OUT as V3
from . import detect, scene as S, tiles as TL

SNAP = ["a castle at night", "a village in the snow", "a lighthouse by the sea at sunset", "a cabin in the forest",
        "a boat on a lake", "a desert with mountains", "a tent under the stars", "houses by the lake at dusk"]


def eval_set(n, seed):
    rng = np.random.default_rng(seed)
    out = [S.scene(rng) for _ in range(n)]
    return [c for c, _, _ in out], [a for _, a, _ in out], np.stack([g.reshape(-1) for _, _, g in out])


def adherence(caps, attrs, grids):
    """Share of NAMED attributes the generated grid shows (time, ground, water, mountains, subject)."""
    hit = {k: [0, 0] for k in ("time", "ground", "water", "mountains", "subject", "trees", "count", "size", "hill", "subject2")}
    for c, a, g in zip(caps, attrs, grids):
        d = detect.attrs_of(np.asarray(g).reshape(S.G, S.G))
        w = set(c.split())
        named_time = {"night": {"night", "stars", "starry", "moon"}, "sunset": {"sunset", "dusk", "evening", "dawn"},
                      "day": {"sunny", "morning", "day"}}[a["time"]]
        if w & named_time:
            hit["time"][1] += 1
            hit["time"][0] += d["time"] == a["time"]
        gw = {"snow": {"snow", "snowy", "winter"}, "sand": {"desert", "sand", "dunes"}, "grass": {"meadow", "grass", "field"}}[a["ground"]]
        if w & gw:
            hit["ground"][1] += 1
            hit["ground"][0] += d["ground"] == a["ground"]
        if w & {"lake", "sea", "ocean", "coast", "beach"}:
            hit["water"][1] += 1
            hit["water"][0] += d["water"]
        if "mountains" in w:
            hit["mountains"][1] += 1
            hit["mountains"][0] += d["mountains"]
        if a.get("trees_named") and w & {"forest", "woods", "trees", "cactuses"} and a["subject"] != "forest":
            hit["trees"][1] += 1
            hit["trees"][0] += d["trees"] >= (3 if a["many_trees"] else 1)
        if a["subject"] != "none":
            hit["subject"][1] += 1
            hit["subject"][0] += a["subject"] in d["subjects"] or (a["subject"] == "village" and "house" in d["subjects"] and "houses" not in w)
        # Mural 3 attributes (only scored when the caption names them)
        if a.get("count_named"):
            k = {"village": "houses", "boat": "boats", "tent": "tents"}[a["subject"]]
            hit["count"][1] += 1
            hit["count"][0] += d[k] >= 3 if a["count_named"] == -3 else d[k] == a["count_named"]
        if a.get("size_named"):
            hit["size"][1] += 1
            hit["size"][0] += any((x == 3) if a["size_named"] == "small" else (x >= 5) for x in d["castle_widths"])
        if a.get("hill_named") and w & {"hill", "hilltop"}:
            hit["hill"][1] += 1
            hit["hill"][0] += ("house" if a["subject"] == "village" else a["subject"]) in d["on_hill"]
        if a.get("subject2_named"):
            hit["subject2"][1] += 1
            hit["subject2"][0] += a["subject2"] in d["subjects"] or (a["subject2"] == "village" and d["houses"] >= 2) \
                or (a["subject2"] == "house" and d["houses"] >= 1)
    per = {k: round(v[0] / v[1], 4) if v[1] else None for k, v in hit.items()}
    tot = sum(v[0] for v in hit.values()) / max(1, sum(v[1] for v in hit.values()))
    return {"overall": round(tot, 4), **per, "n_named": {k: v[1] for k, v in hit.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--cfg", default='{"dm":128,"H":4,"mlp":256,"layers":4}')
    ap.add_argument("--uncond", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="model dir to fine-tune from (same cfg)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = os.environ.get("SPRITESHEET_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
    vocab = T.load_vocab(os.path.join(V3, "vocab.txt"))
    wv = np.load(os.path.join(V3, "wordvec.npy"))
    Tn, Kp = S.G * S.G, len(TL.NAMES)
    cfg = {"model": "v3p", "slots": 0, "N": S.G * TL.P, "L": T.L, "T": Tn, "Kp": Kp, "P": TL.P, "K": len(TL.PALETTE),
           "d": int(wv.shape[1]), "family": "mural", **json.loads(a.cfg)}
    net = (UPatchGPT(cfg) if a.uncond else PatchGPT(cfg, wv)).to(dev)
    if a.init:
        net.load_state_dict(torch.load(os.path.join(a.init, "model.pt"), map_location="cpu"))
    net.emb_noise = 0.0 if a.uncond else 0.1
    fwd = (lambda ids, codes: net.logits(codes)) if a.uncond else (lambda ids, codes: net.logits(ids, codes))
    rng = np.random.default_rng(a.seed + 100)
    vc, va, vg = eval_set(512, 12345)
    v_ids = torch.tensor([T.encode(c, vocab) for c in vc], device=dev)
    v_codes = torch.as_tensor(vg, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.03)
    name = os.path.basename(a.out.rstrip("/"))
    run_dir = os.path.join(ROOT, "artifacts", "runs", name)
    os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"name": name, "family": "mural", "args": vars(a), "cfg": cfg, "tiles": len(TL.NAMES),
               "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "data": "mural.scene procedural captioned scenes, fresh each batch (eval seed 12345)"},
              open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    live = open(os.path.join(run_dir, "train_log.jsonl"), "w")
    snap_ids = torch.tensor([T.encode(p, vocab) for p in SNAP], device=dev)
    snap_noise = torch.tensor(np.stack([RP.gumbel(1, Tn, Kp)] * len(SNAP)), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def validate():
        net.eval()
        nll = acc = 0.0
        for i in range(0, len(v_ids), 128):
            lg = fwd(v_ids[i:i + 128], v_codes[i:i + 128])
            nll += F.cross_entropy(lg.flatten(0, 1), v_codes[i:i + 128].flatten(), reduction="sum").item()
            acc += (lg.argmax(-1) == v_codes[i:i + 128]).float().sum().item()
        net.train()
        return {"val_nll": round(nll / v_codes.numel(), 4), "val_tok_acc": round(acc / v_codes.numel(), 4)}

    @torch.no_grad()
    def snapshot(step):
        if a.uncond:
            return
        from PIL import Image
        net.eval()
        c = sample_guided(net, None, snap_ids, snap_noise, 0.0, a.tau).cpu().numpy()
        net.train()
        ims = [np.pad(TL.rgb(TL.render(x.reshape(S.G, S.G))), ((2, 2), (2, 2), (0, 0)), constant_values=255) for x in c]
        img = np.concatenate([np.concatenate(ims[:4], 1), np.concatenate(ims[4:], 1)], 0)
        Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(
            os.path.join(run_dir, "snapshots", f"step_{step:06d}.png"))

    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        batch = [S.scene(rng) for _ in range(a.batch)]
        ids = torch.tensor([T.encode(c, vocab) for c, _, _ in batch], device=dev)
        codes = torch.as_tensor(np.stack([g.reshape(-1) for _, _, g in batch]), device=dev)
        loss = F.cross_entropy(fwd(ids, codes).flatten(0, 1), codes.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            rec = {"step": step, "loss": round(loss.item(), 4), "s": round(time.time() - t0, 1)}
            if step % 2500 == 0 or step == 1:
                rec.update(validate())
            log.append(rec)
            print(json.dumps(rec), flush=True)
            live.write(json.dumps(rec) + "\n")
            live.flush()
        if step % 5000 == 0 or step == 1:
            snapshot(step)
    net.eval()
    net = net.cpu()
    cfg_out = dict(cfg, steps=a.steps, train_seconds=round(time.time() - t0, 1),
                   params=int(sum(p.numel() for p in net.parameters())), final_log=log[-1])
    json.dump(cfg_out, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"))
    torch.save(net.state_dict(), os.path.join(a.out, "model.pt"))
    np.save(os.path.join(a.out, "patches.npy"), TL.D)
    json.dump({"colors": TL.PALETTE, "tiles": TL.NAMES}, open(os.path.join(a.out, "palette.json"), "w"))
    import shutil
    shutil.copy(os.path.join(V3, "vocab.txt"), os.path.join(a.out, "vocab.txt"))
    for f in ("config.json", "train_log.json"):
        shutil.copy(os.path.join(a.out, f), os.path.join(run_dir, f))
    print("saved", a.out, cfg_out["params"], "params", flush=True)


if __name__ == "__main__":
    main()
