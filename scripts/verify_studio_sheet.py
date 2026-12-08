"""Check the D-65 Studio panels (D-71 layout) on a deployed v4 sheet: for each (prompt, seed, step) tick the step
track, write the inputs, wait for the sprite, read Studio + Prompt back and compare p(picked), top-5, certainty,
word/patch attention, the overlay (sprite so far + attention level) and the certainty bars with reference_p. Also
times how long a one-box step edit takes to show, and restores the sheet's prompt, seed and step afterwards.

uv run python scripts/verify_studio_sheet.py --model artifacts/model/v4s_kd256mtl_sheet_mm --sheet probe
→ artifacts/metrics/studio_sheet_<sheet>.json
"""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402

from spritesheet import reference_p as RP, tokenizer as T  # noqa: E402
from spritesheet.pixcell import gates as G, sheets  # noqa: E402
from spritesheet.pixcell.emit_studio import DEFAULT_PATCH, track_values  # noqa: E402
from spritesheet.pixcell.workbook import rng  # noqa: E402

CASES = [("a frog", 1, 28), ("a golden crown", 2, 10), ("a blue potion", 1, 50)]
CASES_MURAL = [("a cabin in the forest", 1, 40), ("a castle by the lake at night", 1, 100), ("a tent under the stars", 2, 75)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sheet", default="probe")
    a = ap.parse_args()
    if not sheets.available():
        print("NOT RUN: no service-account key/config")
        sys.exit(2)
    w, cfg, vocab, pal, src = G.load_model(a.model)
    wb = G.compile_any(w, cfg, vocab, pal, render=True)
    info = wb.meta["studio"]
    cl = sheets.Client(a.sheet)
    # Mural (D-66) has no slot tokens and samples from all Kp tile tokens
    S, Ks, L, Tn, layers = cfg.get("slots", 0), cfg.get("Ks", cfg["Kp"]), cfg["L"], cfg["T"], cfg["layers"]
    NP, Gd, P_ = Tn - S, int(round((Tn - S) ** 0.5)), cfg["P"]
    vix = T.index_vocab(vocab)
    tr = info["track"]
    rt = f"'Prompt'!{rng(tr['r'], tr['c0'], tr['r'], tr['c0'] + tr['n'] - 1)}"
    set_step = lambda q: cl.values_batch_update([{"range": rt, "values": [track_values(info, q)]}], "USER_ENTERED")
    cur = cl.call("GET", "/values/'Prompt'!B2:B3")["values"]
    nr, nc = wb.dims("Studio")
    pr_, pc_ = wb.dims("Prompt")
    res = []
    for prompt, seed, q in (CASES_MURAL if cfg.get("family") == "mural" else CASES):
        set_step(q)
        got = sheets.set_prompt_and_read(prompt, seed, cl, wb, timeout=1800)
        t0 = time.time()
        for _ in range(120):        # the Studio tab follows the sprite; wait until its selected patch reads back
            st, pv = sheets.read_ranges(cl, [f"'Studio'!{rng(1, 1, nr, nc)}", f"'Prompt'!{rng(1, 1, pr_, pc_)}"])
            if st and st[0] and st[0][0] == q:
                break
            time.sleep(1)
        f = RP.forward(T.encode(prompt, vix), seed, w, cfg, keep=True)
        lg = f["logits"] / cfg.get("tau", 1.0)

        def probs(t):
            x = np.where(np.arange(cfg["Kp"]) < Ks, lg[t], -np.inf)
            e = np.exp(x - x.max())
            return e / e.sum()
        cell = lambda g, r, c: (g[r][c] if r < len(g) and c < len(g[r]) else None)
        t = S + q - 1
        pr = probs(t)
        c = int(f["codes"][t])
        top = np.argsort(-pr, kind="stable")[:5]
        err = []
        err.append(abs(cell(st, 0, 6) - pr[c]))
        ok_top = [int(cell(st, 5 + k, 1)) for k in range(5)] == top.tolist()
        err += [abs(cell(st, 5 + k, 2) - pr[top[k]]) for k in range(5)]
        r_c = 12
        err += [abs(cell(st, r_c - 1 + i, 1) - probs(S + i)[f["codes"][S + i]]) for i in range(NP)]
        A = [np.mean([e / z for e, z in zip(pt["e"], pt["z"])], axis=0) for pt in f["rows"][L - 1 + t]["parts"]]
        r_w = r_c + NP + 1
        err += [abs(cell(st, r_w - 1 + m, l) - A[l][m]) for m in range(L) for l in range(layers)]
        r_p = r_w + L + 1
        for i in range(Gd):
            for j in range(Gd):
                k = L + S + i * Gd + j
                err.append(abs(cell(st, r_p - 1 + i, j) - np.mean([x[k] if k < len(x) else 0.0 for x in A])))
        px = f["pixels"]
        n = px.shape[0]
        qi = np.array([[(y // P_) * Gd + x // P_ + 1 for x in range(n)] for y in range(n)])
        grab = lambda b: np.array([[cell(pv, b["r0"] - 1 + y, b["c0"] - 1 + x) for x in range(n)] for y in range(n)], object)
        mask, tint = info["mask_class"], info["tint"]
        patt = np.array([[cell(st, r_p - 1 + i, j) for j in range(Gd)] for i in range(Gd)], float).ravel()
        mx = max(patt[:q - 1].max() if q > 1 else 0.0, 1e-12)
        lvl = np.where(qi < q, np.floor(3 * patt[np.clip(qi - 1, 0, NP - 1)] / mx + 0.5), 0)
        want_ov = np.where(qi > q, mask, px + tint * np.where(qi == q, info["cur"], lvl))
        grids_ok = bool((grab(info["overlay"]) == want_ov).all())
        b = info["bars"]
        cert = [probs(S + i)[f["codes"][S + i]] for i in range(NP)]
        bars = np.array([[cell(pv, b["r0"] - 1 + i, b["c0"] - 1 + j) for j in range(b["cols"])] for i in range(b["rows"])])
        want_b = np.array([[(2 if j + 1 == q else 0) + (1 if cert[j] >= (b["rows"] - i - 0.5) / b["rows"] else 0)
                            for j in range(b["cols"])] for i in range(b["rows"])])
        grids_ok &= bool((bars == want_b).all())
        errs = sum(1 for row in pv + st for v in row if isinstance(v, str) and v.startswith("#"))
        res.append({"prompt": prompt, "seed": seed, "patch": q, "sprite_match": bool((np.asarray(got["classes"]) == px).all()),
                    "top5_match": ok_top, "max_abs_err": float(max(err)), "grids_match": bool(grids_ok),
                    "error_cells": errs, "studio_lag_s": round(time.time() - t0, 1), "sprite_s": round(got["elapsed_s"], 1)})
        print(res[-1], flush=True)
    # a one-box step edit alone (no prompt change): time until Studio!A1 shows it
    q2 = 40
    set_step(q2 - 1)
    time.sleep(5)
    t0 = time.time()
    cl.values_batch_update([{"range": f"'Prompt'!{rng(tr['r'], tr['c0'] + q2 - 1, tr['r'], tr['c0'] + q2 - 1)}",
                             "values": [[True]]}], "USER_ENTERED")
    while time.time() - t0 < 300:
        v = sheets.read_ranges(cl, ["'Studio'!A1:H1"])[0]
        if v and v[0][0] == q2:
            break
        time.sleep(0.5)
    sel_s = round(time.time() - t0, 1)
    set_step(DEFAULT_PATCH)
    sheets.set_prompt_and_read(cur[0][0], float(cur[1][0]), cl, wb, timeout=1800)   # restore the sheet's prompt
    out = {"model": src.get("source"), "sheet": a.sheet, "cases": res, "step_edit_s": sel_s,
           "pass": all(r["sprite_match"] and r["top5_match"] and r["grids_match"] and r["max_abs_err"] < 1e-9
                       and r["error_cells"] == 0 for r in res), "time": time.strftime("%Y-%m-%d %H:%M"),
           "note": "API timings include read latency; layout D-71 (overlay, certainty bars, step track)"}
    json.dump(out, open(os.path.join(ROOT, "artifacts", "metrics", f"studio_sheet_{a.sheet}.json"), "w"), indent=1)
    print("pass:", out["pass"], "step edit:", sel_s, "s")


if __name__ == "__main__":
    main()
