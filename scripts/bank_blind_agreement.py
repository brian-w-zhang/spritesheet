"""Grader agreement for the blind bank review: compare a duplicate grading folder against the original.

  uv run python scripts/bank_blind_agreement.py --orig base3 --dup base3_dup
Writes artifacts/metrics/bank_blind_agreement_<dup>.json: per-block rec agreement (exact, within 1, mean abs diff,
Pearson r), per-model mean rec under each grader on the shared rows, and how often the two graders order each model
pair the same way on a row.
"""
import argparse, glob, json, os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "artifacts", "bank", "blind")


def load(tag):
    rows = {}
    for fn in glob.glob(os.path.join(B, tag, "review_*.json")):
        for r in json.load(open(fn)):
            rows[str(r["i"])] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--dup", required=True)
    a = ap.parse_args()
    key = json.load(open(os.path.join(B, a.orig, "key.json")))
    models, key = key["models"], key["key"]
    o, d = load(a.orig), load(a.dup)
    ids = sorted(set(o) & set(d), key=int)
    x, y = [], []
    per = {m: ([], []) for m in models}
    for i in ids:
        for L, m in key[i].items():
            x.append(o[i][L]["rec"]); y.append(d[i][L]["rec"])
            per[m][0].append(o[i][L]["rec"] / 8); per[m][1].append(d[i][L]["rec"] / 8)
    x, y = np.array(x), np.array(y)
    pairs = {}
    for ia in range(len(models)):
        for ib in range(ia + 1, len(models)):
            ma, mb = models[ia], models[ib]
            so = np.sign(np.array(per[mb][0]) - np.array(per[ma][0]))
            sd = np.sign(np.array(per[mb][1]) - np.array(per[ma][1]))
            both = (so != 0) & (sd != 0)
            pairs[f"{mb}-{ma}"] = {"same_sign_when_both_nonzero": round(float((so[both] == sd[both]).mean()), 4),
                                   "rows_both_nonzero": int(both.sum()),
                                   "diff_orig": round(float(np.mean(per[mb][0]) - np.mean(per[ma][0])), 4),
                                   "diff_dup": round(float(np.mean(per[mb][1]) - np.mean(per[ma][1])), 4)}
    res = {"orig": a.orig, "dup": a.dup, "rows": len(ids), "blocks": int(len(x)),
           "rec_exact": round(float((x == y).mean()), 4), "rec_within1": round(float((abs(x - y) <= 1).mean()), 4),
           "rec_mean_abs_diff_of8": round(float(abs(x - y).mean()), 3), "rec_pearson": round(float(np.corrcoef(x, y)[0, 1]), 4),
           "mean_rec_orig_vs_dup": {m: [round(float(np.mean(per[m][0])), 4), round(float(np.mean(per[m][1])), 4)] for m in models},
           "pairs": pairs}
    p = os.path.join(ROOT, "artifacts", "metrics", f"bank_blind_agreement_{a.dup}.json")
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
