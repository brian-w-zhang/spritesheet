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
    acc = {}
    for fn in glob.glob(os.path.join(B, a.tag, "review_*.json")):
        for r in json.load(open(fn)):
            ax = prompts[r["i"]].get("axis", "base")
            for L, m in key[str(r["i"])].items():
                d = acc.setdefault(ax, {}).setdefault(m, {"rec": [], "attr": []})
                d["rec"].append(r[L]["rec"])
                d["attr"].append(r[L]["attr"] if r[L].get("attr") is not None else np.nan)
    res = {}
    for ax, dm in sorted(acc.items(), key=lambda kv: -len(next(iter(kv[1].values()))["rec"])):
        res[ax] = {}
        for m in models:
            rec, at = np.array(dm[m]["rec"], float), np.array(dm[m]["attr"], float)
            ok = ~np.isnan(at)
            res[ax][m] = {"rows": int(len(rec)), "rec": round(rec.mean() / 8, 3),
                          "attr": round(float(np.nanmean(at)) / 8, 3) if ok.any() else None,
                          "attr_given_rec": round(float(at[ok].sum() / max(rec[ok].sum(), 1)), 3) if ok.any() else None}
    json.dump(res, open(os.path.join(ROOT, "artifacts", "metrics", f"bank_blind_{a.tag}_by_axis.json"), "w"), indent=1)
    for ax, dm in res.items():
        print(f"{ax:14s} n={dm[models[0]]['rows']:4d}  " + "  ".join(f"{m}: rec {v['rec']:.2f} attr|rec {v['attr_given_rec']}" for m, v in dm.items()))


if __name__ == "__main__":
    main()
