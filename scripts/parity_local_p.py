"""Local end-to-end parity for a trained PatchGPT build (Mosaic or Mural): compile it exactly as it is pushed
(render=True) and check every block against reference_p in HyperFormula and LibreOffice on fixed prompts and seeds.

uv run python scripts/parity_local_p.py --model artifacts/model/mural1_sheet --prompts "a castle at night,..." --seeds 1,2
Writes artifacts/metrics/parity_local_<model>.json.
"""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from spritesheet.pixcell import gates as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True, help="comma-separated")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--engines", default="hyperformula,libreoffice")
    a = ap.parse_args()
    w, cfg, vocab, pal, src = G.load_model(a.model)
    t0 = time.time()
    wb = G.compile_any(w, cfg, vocab, pal, render=True)
    cases = [(p.strip(), int(s)) for p in a.prompts.split(",") for s in a.seeds.split(",")]
    r = G.parity(wb, w, cfg, vocab, cases, tuple(a.engines.split(",")))
    res = {"model": src, "cases": cases, "seconds": round(time.time() - t0, 1), "stats": wb.stats(), "pass": r["pass"],
           "lint_violations": r.get("lint_violations"),
           "engines": {k: {kk: v[kk] for kk in ("n_fail", "error_cells", "per_block") if kk in v} for k, v in r["engines"].items()}}
    name = os.path.basename(a.model.rstrip("/"))
    json.dump(res, open(os.path.join(ROOT, "artifacts", "metrics", f"parity_local_{name}.json"), "w"), indent=1,
              default=G.np_default)
    print(json.dumps({k: v for k, v in res.items() if k != "engines"}, default=G.np_default))
    for k, v in res["engines"].items():
        print(k, "n_fail", v.get("n_fail"), "error_cells", v.get("error_cells"), "blocks", len(v.get("per_block", {})))


if __name__ == "__main__":
    main()
