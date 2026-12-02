"""Blind, all-seed visual review sheets of the generation bank (answers the MP2 critique "best of 8 seeds overstates
typical quality").

  uv run python scripts/bank_blind_sheets.py --models v3,v4skd192,v4skd256 --only base --tag base3 --rows 12
  uv run python scripts/bank_blind_sheets.py --score --tag base3          # after the reviews are in

Each row = one bank prompt; the models' 8 seeds appear as blocks labelled A/B/C... in a per-row random order (the key
is written to artifacts/bank/blind/<tag>/key.json and is never shown to reviewers). No real sprites, no model names.
Reviewers write artifacts/bank/blind/<tag>/review_<sheet>.json: a list of
  {"i": prompt index, "A": {"rec": 0-8, "attr": 0-8 or null}, "B": {...}, ..., "best": "A"|"B"|...|"tie"}
rec  = seeds (of 8) a stranger would name as the prompt's object;  attr = of those, seeds that also show the
prompt's attribute (colour / material / size / mood word), null when the prompt has no attribute.
--score maps the letters back to models and writes artifacts/metrics/bank_blind_<tag>.json: per-model mean rec/8,
per-model share of rows with >= 4/8 recognisable, "best" win rates, and paired bootstrap CIs between models.
"""
import argparse, base64, glob, gzip, json, os, re, sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from make_figures import font  # noqa: E402

BANK = os.path.join(ROOT, "artifacts", "bank")
CELL, GAP, LABEL, BGAP = 56, 4, 250, 26


def hexrgb(pal):
    return np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in pal], np.uint8)


def load():
    html = open(os.path.join(BANK, "index.html")).read()
    data = json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))
    dec = lambda s: np.frombuffer(gzip.decompress(base64.b64decode(s)), np.uint8)
    mods = {k: (dec(m["sprites"]).reshape(-1, m["n"], m["n"]), hexrgb(m["palette"])) for k, m in data["models"].items()}
    return data, mods


def make(a):
    data, mods = load()
    show = a.models.split(",")
    for k in show:
        assert k in mods, (k, list(mods))
    S = len(data["seeds"])
    out = os.path.join(BANK, "blind", a.tag)
    os.makedirs(out, exist_ok=True)
    keep = [i for i, p in enumerate(data["prompts"]) if a.only == "all"
            or (a.only == "base") == (p.get("axis", "base") in ("base", "demo"))]
    if a.axis:
        keep = [i for i in keep if data["prompts"][i].get("axis") == a.axis
                and (a.max_n_train is None or data["prompts"][i].get("n_train", 0) <= a.max_n_train)]
    if a.sample and a.sample < len(keep):
        keep = sorted(np.random.default_rng(a.seed + 1).choice(keep, a.sample, replace=False).tolist())
    rng = np.random.default_rng(a.seed)
    letters = "ABCDEFGH"[: len(show)]
    key, sheets = {}, {}
    f, fs, f10 = font(16), font(14), font(10)
    W = LABEL + len(show) * (S * (CELL + GAP) + BGAP)
    for s0 in range(0, len(keep), a.rows):
        idx = keep[s0:s0 + a.rows]
        sid = f"{s0 // a.rows:03d}"
        H = 10 + len(idx) * (CELL + 26)
        im = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(im)
        for r, i in enumerate(idx):
            perm = rng.permutation(len(show))
            key[str(i)] = {letters[j]: show[perm[j]] for j in range(len(show))}
            y = 10 + r * (CELL + 26)
            d.text((6, y + 4), f"#{i}", fill=(130, 130, 130), font=fs)
            d.text((6, y + 24), data["prompts"][i]["prompt"][:28], fill=(0, 0, 0), font=f)
            x = LABEL
            for j in range(len(show)):
                g, pal = mods[show[perm[j]]]
                d.text((x, y - 2), f"{letters[j]}", fill=(200, 40, 40), font=fs)
                for s in range(S):
                    t = Image.fromarray(pal[g[i * S + s]]).resize((CELL, CELL), Image.NEAREST)
                    im.paste(t, (x, y + 16))
                    x += CELL + GAP
                x += BGAP
        im.save(os.path.join(out, f"sheet_{sid}.png"))
        sheets[sid] = [{"i": i, "prompt": data["prompts"][i]["prompt"]} for i in idx]
    json.dump({"models": show, "rows": a.rows, "seed": a.seed, "only": a.only, "sample": a.sample, "axis": a.axis,
               "max_n_train": a.max_n_train, "key": key},
              open(os.path.join(out, "key.json"), "w"))
    json.dump(sheets, open(os.path.join(out, "sheets.json"), "w"), indent=0)
    print(f"{len(sheets)} sheets, {len(keep)} prompts -> {out}")


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    m = x[r].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def score(a):
    out = os.path.join(BANK, "blind", a.tag)
    K = json.load(open(os.path.join(out, "key.json")))
    show, key = K["models"], K["key"]
    rows = {}
    for fn in sorted(glob.glob(os.path.join(out, "review_*.json"))):
        for r in json.load(open(fn)):
            rows[str(r["i"])] = r
    missing = [i for i in key if i not in rows]
    rec = {m: [] for m in show}
    attr = {m: [] for m in show}
    ar = {m: [0, 0] for m in show}      # sum attr, sum rec over rows with an attribute: "attr given rec"
    best = {m: 0 for m in show}
    ties = 0
    ids = []
    for i, r in rows.items():
        if i not in key:
            continue
        ids.append(i)
        for L, m in key[i].items():
            rec[m].append(r[L]["rec"] / 8)
            if r[L].get("attr") is not None:
                attr[m].append(r[L]["attr"] / 8)
                ar[m][0] += r[L]["attr"]
                ar[m][1] += r[L]["rec"]
        b = r.get("best", "tie")
        if b in key[i]:
            best[key[i][b]] += 1
        else:
            ties += 1
    n = len(ids)
    res = {"tag": a.tag, "models": show, "rows_scored": n, "rows_missing": len(missing), "only": K["only"],
           "rubric": "rec = seeds of 8 a stranger would name as the prompt's object; attr = seeds also showing the attribute word",
           "per_model": {}, "paired": {}, "best_share": {m: round(best[m] / max(n, 1), 4) for m in show},
           "best_tie_share": round(ties / max(n, 1), 4)}
    for m in show:
        x = np.array(rec[m])
        res["per_model"][m] = {"rec_mean": round(float(x.mean()), 4), "rec_ci95": boot(x),
                               "rows_ge_half": round(float((x >= 0.5).mean()), 4),
                               "rows_zero": round(float((x == 0).mean()), 4),
                               "attr_mean": round(float(np.mean(attr[m])), 4) if attr[m] else None,
                               "attr_rows": len(attr[m]),
                               "attr_given_rec": round(ar[m][0] / ar[m][1], 4) if ar[m][1] else None}
    for ia in range(len(show)):
        for ib in range(ia + 1, len(show)):
            ma, mb = show[ia], show[ib]
            dd = np.array(rec[mb]) - np.array(rec[ma])
            res["paired"][f"{mb}-{ma}"] = {"diff": round(float(dd.mean()), 4), "ci95": boot(dd),
                                           "rows_b_better": int((dd > 0).sum()), "rows_a_better": int((dd < 0).sum())}
    p = os.path.join(ROOT, "artifacts", "metrics", f"bank_blind_{a.tag}.json")
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="v3,v4skd192,v4skd256")
    ap.add_argument("--only", choices=["all", "base", "variants"], default="base")
    ap.add_argument("--sample", type=int, default=0, help="random subset of that many prompts (0 = all)")
    ap.add_argument("--axis", default=None, help="only variant prompts of this axis (e.g. seen, state)")
    ap.add_argument("--max-n-train", type=int, default=None, help="with --axis seen: pair seen at most this often")
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    score(a) if a.score else make(a)


if __name__ == "__main__":
    main()
