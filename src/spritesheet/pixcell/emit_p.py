"""Pixcell emitter for SpriteSheet v3-P (PatchGPT; spec: reference_p.forward).

The whole autoregressive sampler is ONE causal grid of formulas: sequence row n only reads rows <= n, and image row
L+t reads the code picked from row L-1+t, so the spreadsheet's dependency graph runs the 64 sampling steps by itself.
One formula per cell, portable subset (docs/05) plus SQRT (RMSNorm) and LN (Gumbel noise, Score tabs only; D-52).
"""
import math

import numpy as np

from .. import tokenizer as T
from ..reference import M31, LCG_A
from ..reference_p import HASH_B, EPS
from .emit import _wtab, emit_tokens, emit_output, emit_about
from .workbook import Spill, Block, Text, Workbook, is_formula, rng


def _lin(Wb: Block, j: int, xrow: str, n: int, scale_ref=None) -> str:
    """(x . W[:, j]) [* r] + b_j for a weight tab whose row j holds W[:, j] then the bias."""
    s = f"SUMPRODUCT({xrow},{Wb.row_range(j, 0, n - 1, Wb.sheet)})"
    if scale_ref:
        s += f"*{scale_ref}"
    return s + f"+{Wb.ref(j, n, Wb.sheet)}"


def emit_stack(wb: Workbook, w, pre: str, X0: Block, N: int, dm: int, H: int, mlp: int, layers: int,
               keymask=lambda m: None, tab=lambda l, part: f"Blk{l + 1}_{part}", is_q=None) -> Block:
    """Transformer blocks over the N rows of X0 (causal). keymask(m) → cell ref of key m's 0/1 mask, None (always a
    key) or False (never a key for other rows: constant 0, no formula; D-53 query rows).
    Returns the final x block. Block names: f"{pre}b{l}.<part>" (trace_p uses the same names)."""
    dh = dm // H
    scale = 1.0 / math.sqrt(dh)
    x = X0
    # v3-PG pruning (D-53): query rows are never keys (no K/V cells, no self weight); in the last layer only query rows
    # need outputs, so the other rows keep just 1/rms, K and V there. Pruned cells are constant 0 (no formula).
    isq = is_q or (lambda n: False)
    pruned = is_q is not None
    for l in range(layers):
        last = pruned and l == layers - 1
        need_out = lambda n, last=last: not last or isq(n)
        p, wp = f"{pre}b{l}.", f"{pre}l{l}."
        Wq = _wtab(wb, tab(l, "Wq"), w[wp + "Wq"].T, w[wp + "bq"])
        Wk = _wtab(wb, tab(l, "Wk"), w[wp + "Wk"].T, w[wp + "bk"])
        Wv = _wtab(wb, tab(l, "Wv"), w[wp + "Wv"].T, w[wp + "bv"])
        Wo = _wtab(wb, tab(l, "Wo"), w[wp + "Wo"].T, w[wp + "bo"])
        W1 = _wtab(wb, tab(l, "W1"), w[wp + "W1"].T, w[wp + "b1"])
        W2 = _wtab(wb, tab(l, "W2"), w[wp + "W2"].T, w[wp + "b2"])
        sq = tab(l, "QKV")
        xs = x.sheet
        xrow = lambda n, x=x, xs=xs: x.row_range(n, sheet=xs)
        rb = wb.add_block(p + "r", sq, 1, 1, N, 1)
        wb.fill(rb, lambda n, _, xrow=xrow: f"=1/SQRT(SUMPRODUCT({xrow(n)},{xrow(n)})/{dm}+{EPS!r})")
        Q = wb.add_block(p + "Q", sq, 1, 3, N, dm)
        K = wb.add_block(p + "K", sq, 1, 4 + dm, N, dm)
        VT = wb.add_block(p + "VT", sq, N + 2, 3, dm, N)
        wb.fill(Q, lambda n, j, xrow=xrow, rb=rb, no=need_out: "=" + _lin(Wq, j, xrow(n), dm, rb.ref(n, 0)) if no(n) else 0.0)
        wb.fill(K, lambda n, j, xrow=xrow, rb=rb: 0.0 if isq(n) else "=" + _lin(Wk, j, xrow(n), dm, rb.ref(n, 0)))
        wb.fill(VT, lambda j, m, xrow=xrow, rb=rb: 0.0 if isq(m) else "=" + _lin(Wv, j, xrow(m), dm, rb.ref(m, 0)))
        sa = tab(l, "Att")
        Es, Zs = [], []
        for h in range(H):
            Eb = wb.add_block(p + f"E{h}", sa, 1, 1 + h * (N + 1), N, N)

            def ecell(n, m, h=h, Q=Q, K=K, sq=sq, no=need_out):
                km = keymask(m) if m < n else None
                if m > n or km is False or not no(n) or (m == n and isq(n)):
                    return 0.0
                s = (f"EXP(SUMPRODUCT({Q.row_range(n, h * dh, h * dh + dh - 1, sq)},"
                     f"{K.row_range(m, h * dh, h * dh + dh - 1, sq)})*{scale!r})")
                return f"={s}*{km}" if km else f"={s}"
            wb.fill(Eb, ecell)
            Es.append(Eb)
        Zb = wb.add_block(p + "Z", sa, N + 2, 1, N, H)
        wb.fill(Zb, lambda n, h, no=need_out: f"=SUM({Es[h].row_range(n, 0, n)})" if no(n) else 0.0)
        sc = tab(l, "Ctx")
        C = wb.add_block(p + "ctx", sc, 1, 1, N, dm)
        wb.fill(C, lambda n, j, no=need_out: (f"=SUMPRODUCT({Es[j // dh].row_range(n, 0, n, sa)},{VT.row_range(j, 0, n, sq)})"
                                              f"/{Zb.ref(n, j // dh, sa)}") if no(n) else 0.0)
        X1 = wb.add_block(p + "x1", sc, N + 2, 1, N, dm)
        wb.fill(X1, lambda n, j, x=x, xs=xs, no=need_out: f"={x.ref(n, j, xs)}+" + _lin(Wo, j, C.row_range(n), dm) if no(n) else 0.0)
        sm = tab(l, "MLP")
        x1row = lambda n: X1.row_range(n, sheet=sc)
        r2 = wb.add_block(p + "r2", sm, 1, 1, N, 1)
        wb.fill(r2, lambda n, _, no=need_out: f"=1/SQRT(SUMPRODUCT({x1row(n)},{x1row(n)})/{dm}+{EPS!r})" if no(n) else 0.0)
        Hd = wb.add_block(p + "hid", sm, 1, 3, N, mlp)
        wb.fill(Hd, lambda n, i, no=need_out: f"=MAX(0,{_lin(W1, i, x1row(n), dm, r2.ref(n, 0))})" if no(n) else 0.0)
        X2 = wb.add_block(p + "x2", sm, N + 2, 3, N, dm)
        wb.fill(X2, lambda n, j, no=need_out: f"={X1.ref(n, j, sc)}+" + _lin(W2, j, Hd.row_range(n), mlp) if no(n) else 0.0)
        x = X2
    return x


def _guidance_cell(wb, g):
    """Guidance weight as an editable input (Prompt!B4; the display starts at row 5). Default = the exported g;
    0 turns guidance off (the unconditional chain still computes)."""
    if not g:
        return None
    wb.set("Prompt", 4, 1, Text("Guidance"))
    wb.set("Prompt", 4, 2, float(g))
    return "Prompt!$B$4"


def compile_p(w, cfg, vocab_words, palette_hex, default_prompt="a red frog", default_seed=1, render=False,
              mmult=None) -> Workbook:
    """mmult (default cfg["mmult"]): per-row array formulas (emit_pm, D-59) instead of per-cell SUMPRODUCT."""
    L, T, Kp, dm, P = T_L(cfg), cfg["T"], cfg["Kp"], cfg["dm"], cfg["P"]
    mmult = bool(cfg.get("mmult", False)) if mmult is None else bool(mmult)
    from .emit_pm import emit_stack_mm, lin_row, wtab_io
    if mmult:
        fold = bool(cfg.get("att_fold", False))
        stack = lambda *a, **k: emit_stack_mm(*a, att_fold=fold, **k)
    else:
        stack = emit_stack
    N = L + T - 1
    S, Ks = int(cfg.get("slots", 0)), int(cfg.get("Ks", Kp))   # v4 slot models (D-57): S palette tokens first
    Gd = int(round((T - S) ** 0.5))
    NPX = Gd * P
    g = float(cfg.get("guidance", 0.0))
    inv_tau = 1.0 / float(cfg.get("tau", 1.0))
    assert len(palette_hex) == cfg["K"] and vocab_words[0] == "<pad>"
    wb = Workbook()
    wb.meta.update({"config": dict(cfg), "model": "v3p", "render": render, "N": NPX, "V": len(vocab_words), "mmult": mmult})
    if cfg.get("pixel"):
        wb.meta["pixel"] = int(cfg["pixel"])        # display cell size in Sheets (Mural's 96x96 scene uses 6 px)
    tk = emit_tokens(wb, w, cfg, vocab_words, default_prompt, default_seed, show_style=False)
    SEED = tk["SEED"]

    # ---- seed state (same as v1/v2: s0 = MOD(INT(ABS(seed)),M31-1)+1, s1 = MOD(48271*s0, M31))
    Sd = "Seed"
    wb.add_block("seed.s0", Sd, 1, 1, 1, 1)
    wb.add_block("seed.s1", Sd, 1, 2, 1, 1)
    wb.set(Sd, 1, 1, f"=MOD(INT(ABS({SEED})),{M31 - 1})+1")
    wb.set(Sd, 1, 2, f"=MOD({LCG_A}*A1,{M31})")
    S1 = "Seed!$B$1"
    wb.meta["seed_range"] = "'Seed'!A1:B1"

    # ---- input rows X0: prompt words, then image tokens fed back from Codes
    Win = wtab_io(wb, "W_in", w["Win"], w["b_in"]) if mmult else _wtab(wb, "W_in", w["Win"].T, w["b_in"])
    Pt = _wtab(wb, "W_postext", w["pos_text"])
    Eb = _wtab(wb, "W_E", w["E"])
    Pi = _wtab(wb, "W_posimg", w["pos_img"])
    Db = _wtab(wb, "W_D", w["D"])
    d = w["wordvec"].shape[1]
    WVr = wb.add_block("WV", "Inputs", 1, 1, L, d)
    X0 = wb.add_block("X0", "Inputs", 1, d + 2, N, dm)
    CODES = wb.add_block("Codes", "Out", 1, 1, T, 1)
    ER = Eb.range("W_E", absolute=True)
    if mmult:
        # one array formula per row. Whole-row lookups are a one-hot MMULT((idx_row=i)*1, table), exact (x*1 + 0s):
        # Google Sheets does NOT vectorise INDEX(range, r, column_array) (it silently returns one value; docs/09
        # speed experiment 4); HyperFormula rejects INDEX(range, r, 0), takes OFFSET only with constant arguments
        # and its FILTER is 1-D only.
        nwv = int(w["wordvec"].shape[0])
        WIX = _idx_row(wb, "WordVec", 1, nwv)
        EIX = _idx_row(wb, "W_E", 2, Eb.nrows, start=0)
        for n in range(L):
            wb.set("Inputs", WVr.r0 + n, WVr.c0, Spill(f"=ARRAYFORMULA(MMULT(({WIX}=Tokens!$D${1 + n})*1,{tk['WV']}))", 1, d))
            wb.set("Inputs", X0.r0 + n, X0.c0, Spill(
                f"=ARRAYFORMULA({lin_row(WVr.row_range(n), *Win)}+{Pt.row_range(n, sheet='W_postext')})", 1, dm))
        for t in range(T - 1):
            wb.set("Inputs", X0.r0 + L + t, X0.c0, Spill(
                f"=ARRAYFORMULA(MMULT(({EIX}={CODES.ref(t, 0, 'Out')})*1,{ER})+{Pi.row_range(t, sheet='W_posimg')})", 1, dm))
    else:
        wb.fill(WVr, lambda n, k: f"=INDEX({tk['WV']},Tokens!$D${1 + n},{k + 1})")

        def x0cell(n, j):
            if n < L:
                return f"=" + _lin(Win, j, WVr.row_range(n), d) + f"+{Pt.ref(n, j, 'W_postext')}"
            t = n - L
            return f"=INDEX({ER},{CODES.ref(t, 0, 'Out')}+1,{j + 1})+{Pi.ref(t, j, 'W_posimg')}"
        wb.fill(X0, x0cell)
    keymask = lambda m: f"Tokens!$E${1 + m}" if m < L else None
    xf = stack(wb, w, "", X0, N, dm, cfg["H"], cfg["mlp"], cfg["layers"], keymask)

    # ---- optional unconditional chain (classifier-free guidance); its weight g is a live input cell (Prompt!B4)
    LU = None
    GC = _guidance_cell(wb, g)
    if g:
        U0 = wb.add_block("U.X0", "U_X0", 1, 1, T, cfg["U_dm"])
        UE = _wtab(wb, "U_W_E", w["U_E"])
        UP = _wtab(wb, "U_W_pos", w["U_pos"])
        US = _wtab(wb, "U_W_start", w["U_start"][None, :])
        UER = UE.range("U_W_E", absolute=True)
        if mmult:
            UIX = _idx_row(wb, "U_W_E", 3, UE.nrows, start=0)
            wb.fill(Block("U_X0", U0.r0, U0.c0, 1, cfg["U_dm"]), lambda _, j: f"={US.ref(0, j, 'U_W_start')}")
            for t in range(1, T):
                wb.set("U_X0", U0.r0 + t, U0.c0, Spill(
                    f"=ARRAYFORMULA(MMULT(({UIX}={CODES.ref(t - 1, 0, 'Out')})*1,{UER})"
                    f"+{UP.row_range(t - 1, sheet='U_W_pos')})", 1, cfg["U_dm"]))
        else:
            wb.fill(U0, lambda t, j: f"={US.ref(0, j, 'U_W_start')}" if t == 0 else
                    f"=INDEX({UER},{CODES.ref(t - 1, 0, 'Out')}+1,{j + 1})+{UP.ref(t - 1, j, 'U_W_pos')}")
        ux = stack(wb, w, "U", U0, T, cfg["U_dm"], cfg["U_H"], cfg["U_mlp"], cfg["U_layers"],
                   tab=lambda l, part: f"U{l + 1}_{part}")
        UWo = wtab_io(wb, "U_W_out", w["U_Wout"], w["U_bout"]) if mmult else _wtab(wb, "U_W_out", w["U_Wout"].T, w["U_bout"])
        urf = wb.add_block("U.rf", "U_Out", 1, 1, T, 1)
        uxr = lambda t: ux.row_range(t, sheet=ux.sheet)
        wb.fill(urf, lambda t, _: f"=1/SQRT(SUMPRODUCT({uxr(t)},{uxr(t)})/{cfg['U_dm']}+{EPS!r})")
        # the unconditional logit is inlined in each Score cell (D-55): no separate 64 x Kp logit tab
        LU = None if mmult else (lambda t, k: _lin(UWo, k, uxr(t), cfg["U_dm"], urf.ref(t, 0, "U_Out")))

    # ---- logits → Gumbel score → code (one MATCH(MAX) per step)
    Wout = wtab_io(wb, "W_out", w["Wout"], w["bout"]) if mmult else _wtab(wb, "W_out", w["Wout"].T, w["bout"])
    xr = lambda t: xf.row_range(L - 1 + t, sheet=xf.sheet)
    rf = wb.add_block("rf", "Out", 1, 3, T, 1)
    wb.fill(rf, lambda t, _: f"=1/SQRT(SUMPRODUCT({xr(t)},{xr(t)})/{dm}+{EPS!r})")
    Sc = wb.add_block("Score", "Score", 1, 1, T, Kp)

    def score(t, k):
        if S and ((k >= Ks) != (t < S)):      # token kind not allowed at this position (spec: score = -1e30)
            return "=-1" + "0" * 30          # -1e30 as a plain literal (HyperFormula rejects 1E+30)
        lc = _lin(Wout, k, xr(t), dm, rf.ref(t, 0, "Out"))
        lg = f"((1+{GC})*({lc})-{GC}*({LU(t, k)}))" if g else f"({lc})"
        u = f"(MOD({LCG_A}*MOD({S1}+{HASH_B}*{t * Kp + k + 1},{M31}),{M31})+0.5)/{M31}"
        return f"={lg}*{inv_tau!r}+(-LN(-LN({u})))"
    if not mmult:
        wb.fill(Sc, score)
    else:
        # Gumbel noise depends on the seed only: its own block, so a prompt change does not recompute it
        # one array formula per row over a constant column-index row 1..Kp (all integers stay < 2^53: exact)
        KI = wb.add_block("KIdx", "Score", 2 * T + 6, 1, 1, Kp)
        wb.fill(KI, lambda _, k: float(k + 1))
        KIR = KI.row_range(0, absolute=True)
        Gm = wb.add_block("Gum", "Score", T + 2, 1, T, Kp)
        for t in range(T):
            wb.set("Score", Gm.r0 + t, Gm.c0, Spill(
                f"=ARRAYFORMULA(-LN(-LN((MOD({LCG_A}*MOD({S1}+{HASH_B}*({t * Kp}+{KIR}),{M31}),{M31})+0.5)/{M31})))", 1, Kp))
        MK = None
        if S:   # slot models: constant mask rows (0 = allowed, -1e30 = not); s + (-1e30) rounds to exactly -1e30
            MK = wb.add_block("SMask", "Score", 2 * T + 3, 1, 2, Kp)
            big = -1e30
            wb.fill(MK, lambda i, k: (0.0 if k >= Ks else big) if i == 0 else (0.0 if k < Ks else big))
        for t in range(T):
            lc = f"(MMULT({xr(t)},{Wout[0]})*{rf.ref(t, 0, 'Out')}+{Wout[1]})"
            if g:
                lu = f"(MMULT({uxr(t)},{UWo[0]})*{urf.ref(t, 0, 'U_Out')}+{UWo[1]})"
                lg = f"((1+{GC})*{lc}-{GC}*{lu})"
            else:
                lg = lc
            body = f"{lg}*{inv_tau!r}+{Gm.row_range(t)}"
            if MK is not None:
                body += f"+{MK.row_range(0 if t < S else 1)}"
            wb.set("Score", Sc.r0 + t, Sc.c0, Spill(f"=ARRAYFORMULA({body})", 1, Kp))
    wb.fill(CODES, lambda t, _: f"=MATCH(MAX({Sc.row_range(t, sheet='Score')}),{Sc.row_range(t, sheet='Score')},0)-1")

    # ---- pixels = patch lookup
    DR = Db.range("W_D", absolute=True)
    px = wb.add_block("Pixels", "Pixels", 1, 1, NPX, NPX)
    shape = lambda y, x: f"INDEX({DR},{CODES.ref(S + (y // P) * Gd + x // P, 0, 'Out')}+1,{(y % P) * P + x % P + 1})"
    if S:
        # slot model: Pal = [0, code_0 - Ks, ..., code_{S-1} - Ks]; pixel = Pal[slot] (slot 0 = transparent)
        PAL = wb.add_block("Pal", "Out", 1, 5, S + 1, 1)
        wb.fill(PAL, lambda t, _: "=0" if t == 0 else f"={CODES.ref(t - 1, 0, 'Out')}-{Ks}")
        PR = PAL.range("Out", absolute=True)
        wb.fill(px, lambda y, x: f"=INDEX({PR},{shape(y, x)}+1,1)")
    else:
        wb.fill(px, lambda y, x: "=" + shape(y, x))
    emit_output(wb, px, palette_hex, render, tk["PROMPT"])
    emit_about(wb, w, cfg, vocab_words, palette_hex, spec="src/spritesheet/reference_p.py")
    if cfg.get("tour", True):
        emit_tour(wb, w, cfg, L, T, S, N, g)
    from .emit_studio import emit_studio, studio_supported
    if cfg.get("studio", True) and studio_supported(wb, cfg):
        from .emit import DISPLAY_R0
        emit_studio(wb, cfg, L, T, S, render, DISPLAY_R0 + NPX + 2)
    return wb


def emit_tour(wb: Workbook, w, cfg, L: int, T: int, S: int, N: int, g: float):
    """Tour tab (D-63): a read-only walk through the pipeline for learners. Column A = step, B = what happens and
    which tab to open, C = a LIVE value from that stage for the current prompt. Nothing reads this tab, so the model's
    outputs (and every parity check) are unchanged; it uses only the core function subset."""
    tr = "Tour"
    layers, H = cfg["layers"], cfg["H"]
    scene = cfg.get("family") == "mural"
    thing = "scene" if scene else "sprite"
    n_par = int(sum(np.asarray(v).size for v in w.values()))
    n_form = sum(1 for cells in wb.sheets.values() for v in cells.values() if is_formula(v))
    # the row that picks the first shape token, and one in the middle of the picture; prompt keys only (cols 1..L)
    t1, t2 = S, S + (T - S) // 2
    def top_word(layer, t):
        sa, n = f"Blk{layer}_Att", L - 1 + t
        keys = Block(sa, 1 + n, 1, 1, L).range(sa)
        allk = Block(sa, 1 + n, 1, 1, n + 1).range(sa)
        return (f'=INDEX(Tokens!$C$1:$C${L},MATCH(MAX({keys}),{keys},0))&"  (prompt words get "'
                f'&INT(100*SUM({keys})/SUM({allk}))&"% of head 1\'s attention here)"')
    codes = lambda a, b: "=" + '&" "&'.join(f"Out!$A${1 + t}" for t in range(a, b))
    words = "=" + '&'.join(f'IF(Tokens!$C${1 + i}="","",Tokens!$C${1 + i}&"="&Tokens!$D${1 + i}&"  ")'
                           for i in range(min(L, 6)))
    rows = [
        ("step", "what happens (open the tab named in [brackets] to see it)", "live value for your prompt"),
        ("0. Size", f"{n_par:,} learned numbers (weights) on the W_* tabs; {n_form:,} formulas compute one sprite. "
                    "No scripts: the spreadsheet's own recalculation is the neural network.", None),
        ("1. Prompt", "You type a prompt in [Prompt] B2 and a seed in B3.", "=Prompt!$B$2"),
        ("2. Words", f"[Tokens] lowercases the prompt and splits it into up to {L} words; each word becomes an id from "
                     "[Vocab] (unknown words get the <unk> id). Shown: word=id.", words),
        ("3. Word vectors", "Each id looks up a row of [WordVec]: a list of numbers that places similar words near "
                            "each other. [Inputs] turns them into the model's rows (word meaning + position).",
         "=Inputs!$A$1"),
        ("4. Transformer", f"{layers} blocks, one set of tabs each: [Blk1_QKV] queries/keys/values, [Blk1_Att] "
                           f"attention ({H} heads: how much each row looks at earlier rows), [Blk1_Ctx] the mix, "
                           f"[Blk1_MLP] a small per-row network. Rows only read rows above them, so the {thing} is drawn "
                           "one token at a time, top to bottom.", None),
        ("4a. Attention", "Layer 1: the prompt word the first shape token looks at most", top_word(1, t1)),
        ("4b. Attention", f"Layer {layers}: the same, for a token in the middle of the sprite", top_word(layers, t2)),
        ("5. Scores", "[Score] gives every possible next token a score (row = drawing step) plus seeded random "
                      "noise, so a different seed gives a different drawing"
                      + (f"; [U*] tabs run a prompt-free copy, and Prompt!B4 (guidance) pushes scores away from it"
                         if g else "") + ". [Out] column A keeps the best-scoring token at each step.", None),
        ("6. Palette", f"The first {S} tokens choose the sprite's {S} colours (numbers = palette entries; slot 0 is transparent). [Out] column E.",
         "=" + '&" "&'.join(f"Out!$E${2 + i}" for i in range(S)) if S else None),
        ("7. Shapes", f"The next {T - S} tokens each pick a {cfg['P']}x{cfg['P']} patch shape from the dictionary [W_D] (0 = empty); "
                     "eight from the middle row of the sprite shown.", codes(max(S, t2 - 4), min(T, t2 + 4))) if not scene else
        ("7. Tiles", f"The {T} tokens each pick one of {cfg['Kp']} {cfg['P']}x{cfg['P']} pixel-art tiles from [W_D] "
                     f"(sky, ground, water, trees, houses, castle parts...), filling a {int(round(T ** 0.5))}x{int(round(T ** 0.5))} grid; "
                     "eight from the middle row shown.", codes(t2 - 4, t2 + 4)),
        ("8. Pixels", "[Pixels] looks up each patch shape and its colour slot; [Prompt] draws the result." if S else
         "[Pixels] looks up each token's pixels in [W_D]; [Prompt] draws the result.", None),
        ("check", "Every formula is checked against a Python reference (src/spritesheet/reference_p.py): the sprite "
                  "read back from this sheet matches it pixel for pixel.", None),
    ]
    rows = [x for x in rows if S or x[0] != "6. Palette"]
    for r, (a, b, c) in enumerate(rows, start=1):
        wb.set(tr, r, 1, Text(a))
        wb.set(tr, r, 2, Text(b))
        if c is not None:
            wb.set(tr, r, 3, c if c.startswith("=") else Text(c))


def _idx_row(wb: Workbook, table: str, r0: int, n: int, start=1) -> str:
    """Constant row start..start+n-1 (one-hot keys for whole-row lookups into `table`) on its own small "Idx" tab, so
    a long row does not widen the table's grid (Sheets counts the whole grid against its 20M-cell limit)."""
    b = wb.add_block(f"{table}.idx", "Idx", r0, 1, 1, n)
    wb.fill(b, lambda _, j: float(j + start))
    return b.range("Idx", absolute=True)


def T_L(cfg):
    assert cfg.get("L", T.L) == T.L
    return T.L


def compile_pg(w, cfg, vocab_words, palette_hex, default_prompt="a red frog", default_seed=1, render=False) -> Workbook:
    """v3-PG (grouped decoding, spec reference_p.forward_g): rows = prompt, then per group query rows and context rows.
    Query rows are never keys of other rows; Score/Codes are indexed by patch position."""
    from ..reference_p import group_rows
    L, T, Kp, dm, P = T_L(cfg), cfg["T"], cfg["Kp"], cfg["dm"], cfg["P"]
    order, rows = group_rows(cfg)
    R = len(rows)
    N = L + R
    Gd = int(round(T ** 0.5))
    NPX = Gd * P
    g = float(cfg.get("guidance", 0.0))
    inv_tau = 1.0 / float(cfg.get("tau", 1.0))
    qrow = {p: L + i for i, (k, p, _) in enumerate(rows) if k == "q"}      # position → sequence row of its query
    wb = Workbook()
    wb.meta.update({"config": dict(cfg), "model": "v3pg", "render": render, "N": NPX, "V": len(vocab_words)})
    tk = emit_tokens(wb, w, cfg, vocab_words, default_prompt, default_seed, show_style=False)
    Sd = "Seed"
    wb.add_block("seed.s0", Sd, 1, 1, 1, 1)
    wb.add_block("seed.s1", Sd, 1, 2, 1, 1)
    wb.set(Sd, 1, 1, f"=MOD(INT(ABS({tk['SEED']})),{M31 - 1})+1")
    wb.set(Sd, 1, 2, f"=MOD({LCG_A}*A1,{M31})")
    wb.meta["seed_range"] = "'Seed'!A1:B1"
    S1 = "Seed!$B$1"
    Win = _wtab(wb, "W_in", w["Win"].T, w["b_in"])
    Pt = _wtab(wb, "W_postext", w["pos_text"])
    Eb = _wtab(wb, "W_E", w["E"])
    Qp = _wtab(wb, "W_qpos", w["qpos"])
    Cp = _wtab(wb, "W_cpos", w["cpos"])
    Db = _wtab(wb, "W_D", w["D"])
    d = w["wordvec"].shape[1]
    WVr = wb.add_block("WV", "Inputs", 1, 1, L, d)
    wb.fill(WVr, lambda n, k: f"=INDEX({tk['WV']},Tokens!$D${1 + n},{k + 1})")
    X0 = wb.add_block("X0", "Inputs", 1, d + 2, N, dm)
    CODES = wb.add_block("Codes", "Out", 1, 1, T, 1)
    ER = Eb.range("W_E", absolute=True)

    def x0cell(n, j):
        if n < L:
            return "=" + _lin(Win, j, WVr.row_range(n), d) + f"+{Pt.ref(n, j, 'W_postext')}"
        kind, p, _ = rows[n - L]
        if kind == "q":
            return f"={Qp.ref(p, j, 'W_qpos')}"
        return f"=INDEX({ER},{CODES.ref(p, 0, 'Out')}+1,{j + 1})+{Cp.ref(p, j, 'W_cpos')}"
    wb.fill(X0, x0cell)

    def keymask(m):
        if m < L:
            return f"Tokens!$E${1 + m}" if m > 0 else None      # prompt row 0 is always a key (start row)
        return False if rows[m - L][0] == "q" else None
    xf = emit_stack(wb, w, "", X0, N, dm, cfg["H"], cfg["mlp"], cfg["layers"], keymask,
                    is_q=lambda n: n >= L and rows[n - L][0] == "q")

    LU = None
    GC = _guidance_cell(wb, g)
    if g:
        U0 = wb.add_block("U.X0", "U_X0", 1, 1, R + 1, cfg["U_dm"])     # row 0 = learned start row
        UE = _wtab(wb, "U_W_E", w["U_E"])
        UQ = _wtab(wb, "U_W_qpos", w["U_qpos"])
        UC = _wtab(wb, "U_W_cpos", w["U_cpos"])
        UER = UE.range("U_W_E", absolute=True)
        USt = _wtab(wb, "U_W_start", w["U_start"][None, :])

        def ux0(i, j):
            if i == 0:
                return f"={USt.ref(0, j, 'U_W_start')}"
            kind, p, _ = rows[i - 1]
            if kind == "q":
                return f"={UQ.ref(p, j, 'U_W_qpos')}"
            return f"=INDEX({UER},{CODES.ref(p, 0, 'Out')}+1,{j + 1})+{UC.ref(p, j, 'U_W_cpos')}"
        wb.fill(U0, ux0)
        uq = lambda m: m > 0 and rows[m - 1][0] == "q"
        ux = emit_stack(wb, w, "U", U0, R + 1, cfg["U_dm"], cfg["U_H"], cfg["U_mlp"], cfg["U_layers"],
                        keymask=lambda m: False if uq(m) else None, tab=lambda l, part: f"U{l + 1}_{part}", is_q=uq)
        UWo = _wtab(wb, "U_W_out", w["U_Wout"].T, w["U_bout"])
        urf = wb.add_block("U.rf", "U_Out", 1, 1, T, 1)
        uxr = lambda p: ux.row_range(qrow[p] - L + 1, sheet=ux.sheet)
        wb.fill(urf, lambda p, _: f"=1/SQRT(SUMPRODUCT({uxr(p)},{uxr(p)})/{cfg['U_dm']}+{EPS!r})")
        LU = lambda p, k: _lin(UWo, k, uxr(p), cfg["U_dm"], urf.ref(p, 0, "U_Out"))   # inlined in Score (D-55)

    Wout = _wtab(wb, "W_out", w["Wout"].T, w["bout"])
    xr = lambda p: xf.row_range(qrow[p], sheet=xf.sheet)
    rf = wb.add_block("rf", "Out", 1, 3, T, 1)
    wb.fill(rf, lambda p, _: f"=1/SQRT(SUMPRODUCT({xr(p)},{xr(p)})/{dm}+{EPS!r})")
    Sc = wb.add_block("Score", "Score", 1, 1, T, Kp)

    def score(p, k):
        lc = _lin(Wout, k, xr(p), dm, rf.ref(p, 0, "Out"))
        lg = f"((1+{GC})*({lc})-{GC}*({LU(p, k)}))" if g else f"({lc})"
        u = f"(MOD({LCG_A}*MOD({S1}+{HASH_B}*{p * Kp + k + 1},{M31}),{M31})+0.5)/{M31}"
        return f"={lg}*{inv_tau!r}+(-LN(-LN({u})))"
    wb.fill(Sc, score)
    wb.fill(CODES, lambda p, _: f"=MATCH(MAX({Sc.row_range(p, sheet='Score')}),{Sc.row_range(p, sheet='Score')},0)-1")
    DR = Db.range("W_D", absolute=True)
    px = wb.add_block("Pixels", "Pixels", 1, 1, NPX, NPX)
    wb.fill(px, lambda y, x: f"=INDEX({DR},{CODES.ref((y // P) * Gd + x // P, 0, 'Out')}+1,{(y % P) * P + x % P + 1})")
    emit_output(wb, px, palette_hex, render, tk["PROMPT"])
    emit_about(wb, w, cfg, vocab_words, palette_hex, spec="src/spritesheet/reference_p.py (forward_g)")
    return wb
