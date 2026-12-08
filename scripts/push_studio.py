"""Redeploy only the Prompt and Studio tabs of a live sheet (D-71), keeping every model tab and the current prompt/seed.

  uv run python scripts/push_studio.py --model artifacts/model/v4s_kd256mtl_sheet_mm --sheet v3

A full push replaces all ~85 tabs; the Studio panels only live on Prompt and Studio, and both tabs are rewritten in
place (deleting them would turn every reference to Prompt!B2 into #REF!). The Prompt tab is cleared (values, formats,
validation, merges, conditional formats, row/column sizes), rewritten from the compiled workbook with the live
prompt and seed kept, and formatted with sheets.format_prompt. Never prints the key or the spreadsheet id.
"""
import argparse, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from spritesheet.pixcell import gates as G, sheets  # noqa: E402
from spritesheet.pixcell.workbook import Text, Workbook  # noqa: E402

TABS = ("Studio", "Prompt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sheet", default="v3")
    a = ap.parse_args()
    if not sheets.available():
        print("NOT RUN: no service-account key/config")
        sys.exit(2)
    w, cfg, vocab, pal, _ = G.load_model(a.model)
    wb = G.compile_any(w, cfg, vocab, pal, render=True)
    cl = sheets.Client(a.sheet)
    t0 = time.time()
    got = cl.call("GET", "", params={"fields": "sheets(properties,conditionalFormats,merges)"})
    tabs = {s["properties"]["title"]: s for s in got["sheets"]}
    missing = [t for t in TABS if t not in tabs]
    if missing:
        sys.exit(f"tabs not on the sheet: {missing} (run a full push first)")
    cur = cl.call("GET", "/values/'Prompt'!B2:B3")["values"]
    prompt, seed = cur[0][0], float(cur[1][0])
    reqs = []
    for name in TABS:
        p = tabs[name]["properties"]
        gid, gp = p["sheetId"], p["gridProperties"]
        nr, nc = wb.dims(name)
        if name == "Prompt":
            d = wb.meta["display"]
            nr, nc = max(nr, d["r0"] + d["n"] + 1), max(nc, d["c0"] + d["n"] + 1)
        rows, cols = max(gp["rowCount"], nr + 2), max(gp["columnCount"], nc + 2)
        reqs.append({"updateSheetProperties": {"properties": {"sheetId": gid, "gridProperties": {
            "rowCount": rows, "columnCount": cols}}, "fields": "gridProperties(rowCount,columnCount)"}})
        if name == "Prompt":
            reqs.append({"unmergeCells": {"range": {"sheetId": gid}}})
            reqs += [{"deleteConditionalFormatRule": {"sheetId": gid, "index": 0}}
                     for _ in tabs[name].get("conditionalFormats", [])]
            for kind, n, px in (("ROWS", rows, 21), ("COLUMNS", cols, 100)):
                reqs.append({"updateDimensionProperties": {"range": {"sheetId": gid, "dimension": kind, "startIndex": 0,
                                                                     "endIndex": n}, "properties": {"pixelSize": px},
                                                           "fields": "pixelSize"}})
        # B2/B3 (prompt, seed) are rewritten right after with the live values, so the model recomputes once
        reqs.append({"updateCells": {"range": {"sheetId": gid},
                                     "fields": "userEnteredValue,userEnteredFormat,dataValidation"}})
    cl.batch_update(reqs)
    sub = Workbook(sheets={k: dict(wb.sheets[k]) for k in TABS}, blocks=wb.blocks, meta=wb.meta)
    sub.sheets["Prompt"][(2, 2)] = Text(prompt)
    sub.sheets["Prompt"][(3, 2)] = seed
    chunks = sheets._chunks(sub)
    for opt, data in chunks:
        cl.values_batch_update(data, opt)
    fmt = sheets.format_prompt(cl, wb, tabs["Prompt"]["properties"]["sheetId"], pixel=wb.meta.get("pixel") or sheets.PIXEL)
    print({"tabs": list(TABS), "value_requests": len(chunks), "cf_rules_deleted": len(tabs["Prompt"].get("conditionalFormats", [])),
           "prompt": prompt, "seed": seed, "s": round(time.time() - t0, 1), "requests": cl.requests, "format": fmt})


if __name__ == "__main__":
    main()
