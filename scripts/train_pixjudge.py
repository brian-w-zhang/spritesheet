"""Pixel-art judge for filtered distillation (D-70): a small contrastive sprite <-> caption model trained ONLY on real
PixelGPT sprites (Sampler3 train split, same augmentation as the models). It is not an evaluation judge: E1 (Qwen3-VL)
and the blind reviews stay independent of it, so filtering with it is not circular.

  uv run python scripts/train_pixjudge.py --steps 6000 --out artifacts/model/pixjudge
Image: 24x24 class grid -> colour embedding -> small CNN.  Text: frozen CLIP word vectors (data/build/v3/wordvec.npy)
-> per-word MLP -> masked mean -> MLP.  InfoNCE with a learned temperature.
Reports held-out retrieval (validation split, 1,000 sprites, image -> caption R@1 / R@10) in <out>/eval.json.
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from spritesheet import tokenizer as T  # noqa: E402
from spritesheet.data.v3 import OUT as V3, Sampler3  # noqa: E402


class PixJudge(nn.Module):
    def __init__(self, wordvec, d=256, ncls=49):
        super().__init__()
        self.emb = nn.Embedding(ncls, 24)
        self.cnn = nn.Sequential(
            nn.Conv2d(24, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GELU(),     # 12
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.GELU(),    # 6
            nn.Conv2d(128, 192, 3, stride=2, padding=1), nn.GELU(),   # 3
            nn.Flatten(), nn.Linear(192 * 9, d))
        self.wv = nn.Embedding.from_pretrained(torch.as_tensor(wordvec, dtype=torch.float32), freeze=True)
        self.tw = nn.Sequential(nn.Linear(wordvec.shape[1], d), nn.GELU(), nn.Linear(d, d))
        self.tt = nn.Sequential(nn.GELU(), nn.Linear(d, d))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def image(self, g):   # g: [B,24,24] int64 class ids
        return F.normalize(self.cnn(self.emb(g).permute(0, 3, 1, 2)), dim=-1)

    def text(self, ids):  # ids: [B,L] token ids, PAD masked
        m = (ids != T.PAD).float().unsqueeze(-1)
        h = (self.tw(self.wv(ids)) * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.tt(h), dim=-1)


def load(path, dev="cpu"):
    net = PixJudge(np.load(os.path.join(V3, "wordvec.npy")))
    net.load_state_dict(torch.load(os.path.join(path, "model.pt"), map_location=dev))
    return net.to(dev).eval()


@torch.no_grad()
def score(net, caps, grids, vocab, dev="cpu", bs=2048):
    """cosine similarity of each (caption, grid) pair."""
    out = []
    for i in range(0, len(caps), bs):
        ids = torch.tensor([T.encode(c, vocab) for c in caps[i:i + bs]], device=dev)
        g = torch.as_tensor(np.asarray(grids[i:i + bs]), dtype=torch.long, device=dev)
        out.append((net.image(g) * net.text(ids)).sum(-1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def retrieval(net, vocab, n=1000, seed=0):
    s = Sampler3("validation", seed=seed)
    caps, g = s.batch(n)
    ids = torch.tensor([T.encode(c, vocab) for c in caps])
    im, tx = net.image(torch.as_tensor(g, dtype=torch.long)), net.text(ids)
    sim = im @ tx.T
    rank = (sim > sim.diag()[:, None]).sum(1)
    # captions can repeat in the validation pool: count a hit when the retrieved caption text equals the true one
    top = sim.topk(10, dim=1).indices.numpy()
    hit1 = np.mean([caps[top[i, 0]] == caps[i] for i in range(n)])
    hit10 = np.mean([caps[i] in {caps[j] for j in top[i]} for i in range(n)])
    return {"n": n, "r_at_1": round(float(hit1), 4), "r_at_10": round(float(hit10), 4), "median_rank": int(rank.median()),
            "chance_r_at_10": round(10 / n, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts", "model", "pixjudge"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    vocab = T.load_vocab(os.path.join(V3, "vocab.txt"))
    net = PixJudge(np.load(os.path.join(V3, "wordvec.npy")))
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    s = Sampler3("train", seed=7, p_short=0.3, p_tiny=0.1)   # same augmentation family as the sprite models
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); log = []
    for step in range(1, a.steps + 1):
        caps, g = s.batch(a.batch)
        ids = torch.tensor([T.encode(c, vocab) for c in caps])
        im, tx = net.image(torch.as_tensor(g, dtype=torch.long)), net.text(ids)
        logits = net.logit_scale.exp().clamp(max=100) * im @ tx.T
        u = np.unique(np.array(caps), return_inverse=True)[1]
        same = torch.as_tensor(u[:, None] == u[None, :])   # duplicate captions are not negatives
        logits_i = logits.masked_fill(same & ~torch.eye(len(caps), dtype=torch.bool), -1e4)
        lbl = torch.arange(len(caps))
        loss = (F.cross_entropy(logits_i, lbl) + F.cross_entropy(logits_i.T, lbl)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == 1:
            r = {"step": step, "loss": round(loss.item(), 4), "s": round(time.time() - t0, 1)}
            if step % 1000 == 0 or step == a.steps:
                net.eval(); r.update(retrieval(net, vocab)); net.train()
            print(json.dumps(r), flush=True); log.append(r)
    torch.save(net.state_dict(), os.path.join(a.out, "model.pt"))
    net.eval(); ev = retrieval(net, vocab)
    json.dump({"steps": a.steps, "batch": a.batch, "eval_validation": ev, "trained_on": "PixelGPT train split only (Sampler3)"},
              open(os.path.join(a.out, "eval.json"), "w"), indent=1)
    print("saved", a.out, ev)


if __name__ == "__main__":
    main()
