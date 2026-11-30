"""Formula / cell counts of a compiled sheet build (no Google API): how big is what we would push?
grid_cells = sum of rows x cols over tabs; Google Sheets refuses a workbook whose grids exceed 20M cells.

  uv run python scripts/count_formulas.py artifacts/model/v4s_kd_sheet_mm [more model dirs] --out artifacts/metrics/x.json
"""
import argparse, collections, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from spritesheet.pixcell import gates as G  # noqa: E402


def count(model_dir):
    w, cfg, vocab, pal, _ = G.load_model(model_dir, model_type=G.model_type_of(model_dir, None))
    wb = G.compile_any(w, cfg, vocab, pal, render=True)
    cells = f = ch = 0
    per = collections.Counter()
    for s, d in wb.sheets.items():
        for v in d.values():
            cells += 1
            if isinstance(v, str) and v.startswith("="):
                f += 1; ch += len(v); per[s] += 1
    grid = sum(a * b for a, b in (wb.dims(s) for s in wb.sheets))
    return {"cells": cells, "grid_cells": grid, "grid_ok": grid < 20_000_000, "formulas": f, "formula_chars": ch, "sheets": len(wb.sheets),
            "mmult": bool(wb.meta.get("mmult")), "dm": cfg["dm"], "per_sheet_top": per.most_common(6)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {m: count(m) for m in a.models}
    for m, r in res.items():
        print(m, {k: v for k, v in r.items() if k != "per_sheet_top"})
    if a.out:
        json.dump({"models": res, "time": time.strftime("%Y-%m-%d %H:%M")}, open(a.out, "w"), indent=1)
