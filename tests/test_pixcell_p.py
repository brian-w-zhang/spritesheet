"""Gate A2 for v3-P: every block of the PatchGPT workbook (random small model) matches reference_p in HyperFormula and
LibreOffice: continuous blocks to 1e-12, codes and pixels exactly. With and without guidance.
Writes artifacts/metrics/parity_ops_v3p.json."""
import json
import os

import numpy as np
import pytest

from spritesheet import reference_p as RP
from spritesheet.pixcell import emit_p, fixtures as F, gates as G
from test_patchgpt import _net

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = [("a red apple", 1), ("Big blue CAT with a hat!!", 7), ("", 3), ("dog " * 14, 123456789), ("zzzunknown", 2),
         ("   pixel   art   sword  ", 2147483646), ("apple", 0), ("a", -4.7)]


def _model(guidance, seed):
    net, unet, D, cfg = _net(seed, guidance > 0)
    w, rc = RP.export(net, D, unet=unet)
    rc["guidance"] = guidance
    V = w["wordvec"].shape[0]
    vocab = F.vocab_words(V, seed)
    pal = F.palette(rc["K"], seed)
    return w, rc, vocab, pal


@pytest.mark.parametrize("guidance", [0.0, 2.0])
def test_parity_v3p(guidance):
    if not os.path.exists(os.path.join(ROOT, "tools", "node_modules", "hyperformula")):
        pytest.skip("HyperFormula not installed (npm ci --prefix tools)")
    w, cfg, vocab, pal = _model(guidance, 3)
    wb = emit_p.compile_p(w, cfg, vocab, pal)
    r = G.parity(wb, w, cfg, vocab, CASES, G.ENGINES)
    out = os.path.join(ROOT, "artifacts", "metrics", "parity_ops_v3p.json")
    prev = json.load(open(out)) if os.path.exists(out) else {}
    prev[f"guidance={guidance:g}"] = {k: v for k, v in r.items() if k != "functions"} | {"functions": r["functions"]}
    json.dump(prev, open(out, "w"), indent=1, default=G.np_default)
    for eng, e in r["engines"].items():
        assert e["n_fail"] == 0 and e["error_cells"] == 0, (eng, e["failures"][:2], e["per_block"])
    assert r["lint_violations"] == 0
    assert r["pass"], {eng: e["max_rel"] for eng, e in r["engines"].items()}


@pytest.mark.parametrize("guidance,sizes", [(0.0, None), (2.0, None), (2.0, "cosine")])
def test_parity_v3pg(guidance, sizes):
    if not os.path.exists(os.path.join(ROOT, "tools", "node_modules", "hyperformula")):
        pytest.skip("HyperFormula not installed (npm ci --prefix tools)")
    from test_patchgpt import _gnet
    net, unet, D, cfg0 = _gnet(3, guidance > 0, sizes)
    w, cfg = RP.export_g(net, D, unet=unet)
    cfg["guidance"] = guidance
    vocab, pal = F.vocab_words(w["wordvec"].shape[0], 3), F.palette(cfg["K"], 3)
    wb = emit_p.compile_pg(w, cfg, vocab, pal)
    r = G.parity(wb, w, cfg, vocab, CASES, G.ENGINES)
    out = os.path.join(ROOT, "artifacts", "metrics", "parity_ops_v3p.json")
    prev = json.load(open(out)) if os.path.exists(out) else {}
    prev[f"grouped,guidance={guidance:g}" + (f",sizes={sizes}" if sizes else "")] = {k: v for k, v in r.items()}
    json.dump(prev, open(out, "w"), indent=1, default=G.np_default)
    for eng, e in r["engines"].items():
        assert e["n_fail"] == 0 and e["error_cells"] == 0, (eng, e["failures"][:2])
    assert r["lint_violations"] == 0 and r["pass"]


def _slot_model(guidance, seed=3):
    """small random v4 slot model (4 palette tokens + 16 2x2 shape tokens) with an optional U chain."""
    import torch
    from spritesheet.patchgpt import PatchGPT, UPatchGPT
    from spritesheet.slots import NS
    torch.manual_seed(seed)
    r = np.random.default_rng(seed)
    Ks, nc, Tsh = 40, 6, 16
    T, K = NS + Tsh, Ks + nc
    cfg = {"model": "v3p", "N": 8, "L": 12, "T": T, "Kp": K, "P": 2, "K": nc - 1, "d": 16, "dm": 32, "H": 4, "mlp": 48,
           "layers": 2, "slots": NS, "Ks": Ks}
    net = PatchGPT(cfg, r.normal(0, 1, (50, 16))).double()
    unet = UPatchGPT({"dm": 24, "H": 2, "mlp": 32, "layers": 1, "T": T, "Kp": K}).double() if guidance else None
    with torch.no_grad():
        for m in (net, unet) if unet is not None else (net,):
            for n_, p in m.named_parameters():
                p.copy_(torch.randn_like(p) * 0.4 + (1.0 if n_.endswith(".g") else 0.0))
    D = r.integers(0, NS + 1, (Ks, 4))
    w, rc = RP.export(net.eval(), D, unet=None if unet is None else unet.eval())
    rc["guidance"] = guidance
    return w, rc, F.vocab_words(w["wordvec"].shape[0], seed), F.palette(rc["K"], seed)


@pytest.mark.parametrize("guidance", [0.0, 1.0])
def test_parity_v4_slots(guidance):
    if not os.path.exists(os.path.join(ROOT, "tools", "node_modules", "hyperformula")):
        pytest.skip("HyperFormula not installed (npm ci --prefix tools)")
    w, cfg, vocab, pal = _slot_model(guidance)
    wb = emit_p.compile_p(w, cfg, vocab, pal)
    r = G.parity(wb, w, cfg, vocab, CASES, G.ENGINES)
    out = os.path.join(ROOT, "artifacts", "metrics", "parity_ops_v3p.json")
    prev = json.load(open(out)) if os.path.exists(out) else {}
    prev[f"slots,guidance={guidance:g}"] = {k: v for k, v in r.items()}
    json.dump(prev, open(out, "w"), indent=1, default=G.np_default)
    for eng, e in r["engines"].items():
        assert e["n_fail"] == 0 and e["error_cells"] == 0, (eng, e["failures"][:2], e["per_block"])
        assert "Pal" in e["per_block"] and "Pixels" in e["per_block"], e["per_block"].keys()
    assert r["lint_violations"] == 0 and r["pass"]


@pytest.mark.parametrize("kind,guidance,fold", [("v3p", 0.0, False), ("v3p", 2.0, False), ("slots", 0.0, False),
                                             ("slots", 1.0, False), ("v3p", 2.0, True), ("slots", 1.0, True)])
def test_parity_mmult(kind, guidance, fold):
    """D-59: the MMULT build (per-row array formulas) matches the spec on both engines, block by block.
    fold: D-61 attention (one formula per row and head, Z inlined)."""
    if not os.path.exists(os.path.join(ROOT, "tools", "node_modules", "hyperformula")):
        pytest.skip("HyperFormula not installed (npm ci --prefix tools)")
    w, cfg, vocab, pal = _model(guidance, 3) if kind == "v3p" else _slot_model(guidance)
    cfg = {**cfg, "att_fold": fold}
    wb = emit_p.compile_p(w, cfg, vocab, pal, mmult=True)
    r = G.parity(wb, w, cfg, vocab, CASES, G.ENGINES)
    out = os.path.join(ROOT, "artifacts", "metrics", "parity_ops_v3p.json")
    prev = json.load(open(out)) if os.path.exists(out) else {}
    prev[f"mmult,{kind},guidance={guidance:g}" + (",att_fold" if fold else "")] = {k: v for k, v in r.items()}
    json.dump(prev, open(out, "w"), indent=1, default=G.np_default)
    for eng, e in r["engines"].items():
        assert e["n_fail"] == 0 and e["error_cells"] == 0, (eng, e["failures"][:2])
        for blk in ("b0.Q", "b0.V", "b0.E0", "b0.ctx", "b0.hid", "b0.x2", "Gum", "Score", "Codes", "Pixels"):
            assert blk in e["per_block"], (eng, blk)
    assert r["lint_violations"] == 0 and r["pass"]


@pytest.mark.parametrize("render,kind", [(False, "slots"), (True, "slots"), (True, "tiles")])
def test_studio_panels(render, kind):
    """D-65 Studio panels: p(picked), top-5, word and patch attention match reference_p (HyperFormula), no error cells
    outside the Sheets-only SPARKLINE, lint clean, and the model blocks still match the spec."""
    if not os.path.exists(os.path.join(ROOT, "tools", "node_modules", "hyperformula")):
        pytest.skip("HyperFormula not installed (npm ci --prefix tools)")
    from spritesheet import tokenizer as TK
    from spritesheet.oracles import hyperformula as HF
    from spritesheet.pixcell import lint
    w, cfg, vocab, pal = _slot_model(1.0) if kind == "slots" else _model(2.0, 3)   # tiles: no palette tokens (Mural)
    wb = emit_p.compile_p(w, cfg, vocab, pal, mmult=True, render=render)
    info = wb.meta["studio"]
    assert lint.lint(wb)["violations"] == []
    S, Ks, L, T, H = cfg.get("slots", 0), cfg.get("Ks", cfg["Kp"]), cfg["L"], cfg["T"], cfg["H"]
    NP, Gd = T - S, int(round((T - S) ** 0.5))
    from spritesheet.pixcell.emit_studio import track_values
    tr = info["track"]
    def track(q, jump=False):   # D-71: step = the furthest ticked box (jump: only that box ticked, plus box 1)
        v = [k == 0 or k == q - 1 for k in range(tr["n"])] if jump else track_values(info, q)
        return [("Prompt", tr["r"], tr["c0"] + k, x) for k, x in enumerate(v)]
    cases = [("a red apple", 1, 3, False), ("Big blue CAT with a hat!!", 7, 16, True), ("zzzunknown", 2, 1, False)]
    out = HF.run(wb, [{"prompt": p, "seed": s, "set": track(q, j), "read": ["Studio", "Prompt"]}
                      for p, s, q, j in cases])
    vi = TK.index_vocab(vocab)
    for (p, s, q, _), r in zip(cases, out["runs"]):
        g = r["values"]["Studio"]
        ids = TK.encode(p, vi)
        f = RP.forward(ids, s, w, cfg, keep=True)
        lg = f["logits"] / cfg.get("tau", 1.0)
        def probs(t):
            x = np.where(np.arange(cfg["Kp"]) < Ks, lg[t], -np.inf)
            e = np.exp(x - x.max())
            return e / e.sum()
        t = S + q - 1
        pr = probs(t)
        c = int(f["codes"][t])
        assert g[0][0] == q and g[0][5] == c
        assert abs(g[0][6] - pr[c]) < 1e-9
        assert g[0][7] == int((pr > pr[c]).sum()) + 1
        top = np.argsort(-pr, kind="stable")[:5]
        assert [int(g[5 + k][1]) for k in range(5)] == top.tolist()
        assert np.allclose([g[5 + k][2] for k in range(5)], pr[top], atol=1e-9)
        cert = [g[11 + i][1] for i in range(NP)]
        assert np.allclose(cert, [probs(S + i)[f["codes"][S + i]] for i in range(NP)], atol=1e-9)
        parts = f["rows"][L - 1 + t]["parts"]
        A = [np.mean([e / z for e, z in zip(pt["e"], pt["z"])], axis=0) for pt in parts]
        r_w = 12 + NP + 1
        for m in range(L):
            for l in range(cfg["layers"]):
                assert abs(g[r_w - 1 + m][l] - A[l][m]) < 1e-9, (p, m, l)
        r_p = r_w + L + 1
        for i in range(Gd):
            for j in range(Gd):
                k = L + S + i * Gd + j
                want = np.mean([a[k] if k < len(a) else 0.0 for a in A])
                assert abs(g[r_p - 1 + i][j] - want) < 1e-9
        if render:   # whole-grid panels (D-71): the overlay (sprite so far + attention level) and the certainty bars
            pv, px, P_ = r["values"]["Prompt"], f["pixels"], cfg["P"]
            n = px.shape[0]
            qi = np.array([[(y // P_) * Gd + x // P_ + 1 for x in range(n)] for y in range(n)])
            grab = lambda b: np.array([[pv[b["r0"] - 1 + y][b["c0"] - 1 + x] for x in range(n)] for y in range(n)], object)
            mask, tint = info["mask_class"], info["tint"]
            patt = np.array([[g[r_p - 1 + i][j] for j in range(Gd)] for i in range(Gd)])
            earlier = patt.ravel()[:q - 1]
            mx = earlier.max() if len(earlier) else 0.0
            ov = grab(info["overlay"])
            for y in range(n):
                for x in range(n):
                    k = int(qi[y, x])
                    if k > q:
                        assert ov[y, x] == mask
                    elif k == q:
                        assert ov[y, x] == px[y, x] + tint * info["cur"]
                    else:
                        lvl = int(3 * patt.ravel()[k - 1] / max(mx, 1e-12) + 0.5)
                        assert ov[y, x] == px[y, x] + tint * lvl, (p, y, x, ov[y, x], lvl)
            b = info["bars"]
            bars = np.array([[pv[b["r0"] - 1 + i][b["c0"] - 1 + j] for j in range(b["cols"])] for i in range(b["rows"])])
            want = np.array([[(2 if j + 1 == q else 0) + (1 if cert[j] >= (b["rows"] - i - 0.5) / b["rows"] else 0)
                              for j in range(b["cols"])] for i in range(b["rows"])])
            assert (bars == want).all()
        bad = [(sh, i, j, v) for sh in ("Studio", "Prompt") for i, row in enumerate(r["values"][sh]) for j, v in
               enumerate(row) if isinstance(v, str) and v.startswith("#")]
        assert not bad, bad[:5]
