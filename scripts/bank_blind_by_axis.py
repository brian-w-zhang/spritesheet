"""Break a blind bank review down by the prompt's variant axis (colour, material, state, ...).

  uv run python scripts/bank_blind_by_axis.py --tag var3
Writes artifacts/metrics/bank_blind_<tag>_by_axis.json: per axis and model, rows, mean rec/8, mean attr/8 and
attr given rec (sum attr / sum rec).
"""
import argparse, glob, json, os, re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "artifacts", "bank", "blind")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    html = open(os.path.join(ROOT, "artifacts", "bank", "index.html")).read()
    prompts = json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))["prompts"]
    K = json.load(open(os.path.join(B, a.tag, "key.json")))
    models, key = K["models"], K["key"]
    acc, ntr = {}, {}
    for fn in glob.glob(os.path.join(B, a.tag, "review_*.json")):
        for r in json.load(open(fn)):
            ax = prompts[r["i"]].get("axis", "base")
            for L, m in key[str(r["i"])].items():
                d = acc.setdefault(ax, {}).setdefault(m, {"rec": [], "attr": []})
                d["rec"].append(r[L]["rec"])
                d["attr"].append(r[L]["attr"] if r[L].get("attr") is not None else np.nan)
                n = prompts[r["i"]].get("n_train")
                if ax == "seen" and n is not None and r[L].get("attr") is not None:
                    ntr.setdefault(m, []).append((n, r[L]["rec"], r[L]["attr"]))
    res = {}
    for ax, dm in sorted(acc.items(), key=lambda kv: -len(next(iter(kv[1].values()))["rec"])):
        res[ax] = {}
        for m in models:
            rec, at = np.array(dm[m]["rec"], float), np.array(dm[m]["attr"], float)
            ok = ~np.isnan(at)
            res[ax][m] = {"rows": int(len(rec)), "rec": round(rec.mean() / 8, 3),
                          "attr": round(float(np.nanmean(at)) / 8, 3) if ok.any() else None,
                          "attr_given_rec": round(float(at[ok].sum() / max(rec[ok].sum(), 1)), 3) if ok.any() else None}
    # caption-seen modifiers: does showing the modifier depend on how often "<modifier> <noun>" is in training captions?
    bins = [(2, 3), (3, 6), (6, 20), (20, 10 ** 9)]
    res["seen_by_n_train"] = {m: {f"{lo}-{hi if hi < 10 ** 9 else 'inf'}": (lambda z: {
        "rows": len(z), "rec": round(float(np.mean([x[1] for x in z])) / 8, 3) if z else None,
        "attr_given_rec": round(sum(x[2] for x in z) / max(sum(x[1] for x in z), 1), 3) if z else None})(
        [x for x in v if lo <= x[0] < hi]) for lo, hi in bins} for m, v in ntr.items()}
    json.dump(res, open(os.path.join(ROOT, "artifacts", "metrics", f"bank_blind_{a.tag}_by_axis.json"), "w"), indent=1)
    print(json.dumps(res.get("seen_by_n_train", {}), indent=0))
    for ax, dm in res.items():
        if ax == "seen_by_n_train":
            continue
        print(f"{ax:14s} n={dm[models[0]]['rows']:4d}  " + "  ".join(f"{m}: rec {v['rec']:.2f} attr|rec {v['attr_given_rec']}" for m, v in dm.items()))


if __name__ == "__main__":
    main()
