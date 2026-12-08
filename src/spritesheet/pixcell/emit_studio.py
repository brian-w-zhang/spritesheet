"""Studio panels (D-65, layout D-71): explain one inference on the Prompt tab, around the sprite.

Everything here only READS cells the model already computes (Score, Gum, Codes, Pal, attention E/Z, Pixels), so the
model's outputs and every parity check are unchanged, and moving the step recalculates only these panels.

Prompt tab (D-71: everything beside the sprite or right under it):
  * right of the sprite: the sprite as it was at the selected step, with attention to earlier patches tinted green on
    it (3 levels, relative to the strongest) and the patch being drawn tinted amber; then the top-5 shapes the model
    weighed (drawn in the sprite's colours, with probabilities, side by side), the pick, and how much attention each
    prompt word got (mean and per layer);
  * right under the sprite: certainty bars, one column per drawing step (p(picked shape)), the selected step in amber,
    standing on the step track: one checkbox per step, step = the furthest ticked box (pure formulas, no script).
The computations sit on a "Studio" helper tab. Probabilities are softmax(guided logits / tau) over the shape tokens:
the Score row minus its Gumbel noise row (exact up to one rounding of the noise).
Needs the MMULT build (Gum block) and D-59 attention (Z block); slot models only (palette tokens first).
"""
from .workbook import Block, Spill, Text, Workbook

MASK_COLOUR = "#b9b4c2"   # same "not drawn yet" colour as the v2 filmstrip
CAND = 5                   # top-k candidate shapes shown
UP = 2                     # candidate shapes drawn at 2x (a 3x3 shape = 6x6 pixel cells)
DEFAULT_PATCH = 28
BARS = 8                   # certainty bar height in cells (p quantised to 1/8)
TINT = 100                 # overlay value = class + TINT * level (level 1-3 = attention, CUR = the patch being drawn)
CUR = 4
TINT_RGB = "#1f8a4c"
CUR_RGB = "#ffb000"
TINT_ALPHA = {1: 0.25, 2: 0.45, 3: 0.65, CUR: 0.55}


def track_values(info: dict, step: int) -> list:
    """Checkbox values (one row) that select `step` on the D-71 step track: boxes 1..step ticked."""
    return [k < step for k in range(info["track"]["n"])]


def studio_supported(wb: Workbook, cfg) -> bool:
    return "Gum" in wb.blocks and "b0.Z" in wb.blocks


def emit_studio(wb: Workbook, cfg, L: int, T: int, S: int, render: bool) -> dict:
    """Emit the Studio helper tab and the Prompt panels around the display. Returns layout info (also in
    wb.meta["studio"]) for the Sheets formatter."""
    P, St = "Prompt", "Studio"
    Kp, layers, H, Pp = cfg["Kp"], cfg["layers"], cfg["H"], cfg["P"]
    Gd = int(round((T - S) ** 0.5))
    NP = Gd * Gd                      # number of shape patches (64)
    NPX = Gd * Pp
    N = L + T - 1
    K = cfg["K"]
    MASK = K + 1
    Sc, Gm, Cd, Px = (wb.blocks[k] for k in ("Score", "Gum", "Codes", "Pixels"))
    Pal = wb.blocks.get("Pal")                 # slot models: shape slot -> colour; tile models draw classes directly
    scene = cfg.get("family") == "mural"
    thing, unit = ("scene", "tile") if scene else ("sprite", "patch")
    shape_w = "tile" if scene else "shape"
    up = UP if Pp <= 4 else 1
    Db = wb.blocks["W_D"]
    DR = Db.range("W_D", absolute=True)
    PALR = Pal.range("Out", absolute=True) if Pal is not None else None
    code = lambda t: Cd.ref(t, 0, "Out", absolute=True)

    d = wb.meta["display"]
    d_r0, d_c0 = d["r0"], d["c0"]
    default = DEFAULT_PATCH if S else (2 * Gd // 3) * Gd + Gd // 3 + 1
    TRACK = Block(P, d_r0 + NPX + 1 + BARS, d_c0, 1, NP).range(P, absolute=True)

    # ------------------------------------------------------------------ Studio helper tab
    # row 1: patch #, token t+1 (Score row), attention row n+1, max, Z, picked code, p(picked), rank
    sel = "Studio!$A$1"
    wb.add_block("Studio.sel", St, 1, 1, 1, 9)
    SI = wb.add_block("Studio.sidx", St, 2, 10, 1, NP)        # constant 1..NP (step index row)
    wb.fill(SI, lambda _, j: float(j + 1))
    SIR = SI.row_range(0, sheet=St, absolute=True)
    # D-71: step = the furthest ticked box of the track (a 1x1 array formula, so xlsx engines evaluate it as an array)
    wb.set(St, 1, 1, Spill(f"=ARRAYFORMULA(MAX(1,MAX({SIR}*{TRACK})))", 1, 1))
    wb.set(St, 1, 2, f"=$A$1+{S}")                           # Score / Codes row (1-based) of the picked shape
    wb.set(St, 1, 3, f"=$A$1+{S + L - 1}")                   # attention row (1-based) whose output picked it
    TI = wb.add_block("Studio.tidx", St, 3, 1, 1, T)          # constant 1..T (one-hot row selector)
    wb.fill(TI, lambda _, j: float(j + 1))
    TIR = TI.row_range(0, absolute=True)
    LR = wb.add_block("Studio.lrow", St, 4, 1, 1, Kp)         # guided logits / tau of the selected step
    oh = f"({TIR}=$B$1)*1"
    wb.set(St, 4, 1, Spill(f"=ARRAYFORMULA(MMULT({oh},{Sc.range('Score', absolute=True)})"
                           f"-MMULT({oh},{Gm.range('Score', absolute=True)}))", 1, Kp))
    lrow = LR.row_range(0, absolute=True)
    wb.set(St, 1, 4, f"=MAX({lrow})")
    wb.set(St, 1, 5, f"=SUMPRODUCT(EXP({lrow}-$D$1))")
    wb.set(St, 1, 6, f"=INDEX(Out!$A$1:$A${T},$B$1,1)")
    wb.set(St, 1, 7, f"=EXP(INDEX({lrow},1,$F$1+1)-$D$1)/$E$1")
    wb.set(St, 1, 8, f"=SUMPRODUCT(({lrow}>INDEX({lrow},1,$F$1+1))*1)+1")
    # rows 6..: top-k (value, code, p)
    TOP = wb.add_block("Studio.top", St, 6, 1, CAND, 3)
    for k in range(CAND):
        r = 6 + k
        wb.set(St, r, 1, f"=LARGE({lrow},{k + 1})")
        wb.set(St, r, 2, f"=MATCH(A{r},{lrow},0)-1")
        wb.set(St, r, 3, f"=EXP(A{r}-$D$1)/$E$1")
    # certainty per shape step: col A = the picked shape's logit, col B = p(picked) = 1 / sum_k exp(l_k - l_picked)
    # (SUMPRODUCT evaluates the row arithmetic in every engine; masked tokens give exp(-1e30) = 0)
    r_c = 6 + CAND + 1
    CERT = wb.add_block("Studio.cert", St, r_c, 1, NP, 2)
    for q in range(NP):
        t, r = S + q, r_c + q
        sr, gr = Sc.row_range(t, sheet="Score"), Gm.row_range(t, sheet="Score")
        wb.set(St, r, 1, f"=INDEX({sr},1,{code(t)}+1)-INDEX({gr},1,{code(t)}+1)")
        wb.set(St, r, 2, f"=1/SUMPRODUCT(EXP({sr}-{gr}-A{r}))")
    # attention from the selected row: per layer, head-mean of E_h[n, m] / Z[n, h]
    def att(l, m):
        if m >= N:                      # the last patch is never fed back, so nothing can attend to it
            return "0"
        terms = []
        for h in range(H):
            E, Z = wb.blocks[f"b{l}.E{h}"], wb.blocks[f"b{l}.Z"]
            sa = E.sheet
            terms.append(f"INDEX({E.range(sa, absolute=True)},$C$1,{m + 1})"
                         f"/INDEX({Block(sa, Z.r0, Z.c0 + h, N, 1).range(sa, absolute=True)},$C$1,1)")
        return f"({'+'.join(terms)})/{H}"
    r_w = r_c + NP + 1
    WATT = wb.add_block("Studio.watt", St, r_w, 1, L, layers + 1)   # cols: layer 1..layers, mean
    for m in range(L):
        for l in range(layers):
            wb.set(St, r_w + m, 1 + l, "=" + att(l, m))
        wb.set(St, r_w + m, 1 + layers, f"=SUM({WATT.row_range(m, 0, layers - 1)})/{layers}")
    r_p = r_w + L + 1
    PATT = wb.add_block("Studio.patt", St, r_p, 1, Gd, Gd)          # mean over layers of attention to patch q
    wb.fill(PATT, lambda i, j: "=(" + "+".join(att(l, L + S + i * Gd + j) for l in range(layers)) + f")/{layers}")
    Q8 = wb.add_block("Studio.q8", St, r_p, Gd + 2, Gd, Gd)         # patch number 1..NP of each patch
    wb.fill(Q8, lambda i, j: float(i * Gd + j + 1))
    wb.set(St, 1, 9, Spill(f"=ARRAYFORMULA(MAX({PATT.range(St, absolute=True)}*({Q8.range(St, absolute=True)}<$A$1)))", 1, 1))
    MX = "Studio!$I$1"                                              # strongest attention to an earlier patch
    # certainty-bar constants: ones column, thresholds (bar row i is filled when p >= (BARS - i - 0.5) / BARS), ones row
    BC = wb.add_block("Studio.barc", St, r_p + Gd + 1 + NPX + 1, 1, BARS, 2)
    wb.fill(BC, lambda i, j: 1.0 if j == 0 else (BARS - i - 0.5) / BARS)
    ON8, LVR = BC.col_range(0, St, absolute=True), BC.col_range(1, St, absolute=True)
    ONB = wb.add_block("Studio.onesr", St, 5, 1, 1, NP)
    wb.fill(ONB, lambda _, j: 1.0)
    ONR = ONB.row_range(0, sheet=St, absolute=True)
    # constants for the whole-grid array formulas: patch number (1-based) of each pixel, and the 0/1 upsampling
    # matrix U (pixel row -> patch row), so a patch-level 8x8 map becomes pixels as MMULT(MMULT(U, M), TRANSPOSE(U))
    r_q = r_p + Gd + 1
    QI = wb.add_block("Studio.qidx", St, r_q, 1, NPX, NPX)
    wb.fill(QI, lambda y, x: float((y // Pp) * Gd + x // Pp + 1))
    QR = QI.range(St, absolute=True)
    UB = wb.add_block("Studio.up", St, r_q, NPX + 2, NPX, Gd)
    wb.fill(UB, lambda y, j: 1.0 if y // Pp == j else 0.0)
    UR = UB.range(St, absolute=True)
    PXR = Px.range("Pixels", absolute=True)

    # ------------------------------------------------------------------ Prompt panels (D-71 layout)
    # Right of the sprite (rows of the display): the sprite so far with attention tinted on it, then a panel with the
    # top-5 shapes (horizontal), the pick, and per-word attention. One row under the sprite: certainty bars, one column
    # per step, sitting right on the step track (one checkbox per step; step = the furthest ticked box).
    def label(r, c, s):
        wb.set(P, r, c, Text(s))
    bold = []
    r_t = d_r0 - 1                               # title row above the display (row 4)
    c_ov = d_c0 + NPX + 1                        # overlay: sprite so far + attention tint
    c_pn = c_ov + NPX + 1                        # panel
    step_s = f'"Step "&{sel}&" of {NP}'
    wb.set(P, r_t, c_ov, f'="Step "&{sel}&": so far (green = looked at)"')
    bold.append((r_t, c_ov))
    wb.add_block("StudioOverlay", P, d_r0, c_ov, NPX, NPX)
    if render:
        upm = f"MMULT(MMULT({UR},{PATT.range(St, absolute=True)}),TRANSPOSE({UR}))"
        bucket = f"INT(3*{upm}/MAX({MX},0.000000000001)+0.5)"
        wb.set(P, d_r0, c_ov, Spill(f"=ARRAYFORMULA(IF({QR}<{sel},{PXR}+{TINT}*{bucket},"
                                    f"IF({QR}={sel},{PXR}+{TINT * CUR},{MASK})))", NPX, NPX))
    wb.set(P, r_t, c_pn, f'={step_s}: the {CAND} {shape_w}s it weighed most"' if Pal is None else
           f'={step_s}: the {CAND} {shape_w}s it weighed most, in this {thing}\'s colours"')
    bold.append((r_t, c_pn))
    cands = []
    sz = Pp * up
    for k in range(CAND):
        cc = c_pn + k * (sz + 1)
        cb = wb.add_block(f"StudioCand{k + 1}", P, d_r0, cc, sz, sz)
        if render:
            px_of = lambda y, x, k=k: f"INDEX({DR},Studio!$B${6 + k}+1,{(y // up) * Pp + x // up + 1})"
            wb.fill(cb, (lambda y, x, k=k: f"=INDEX({PALR},{px_of(y, x)}+1,1)") if PALR else
                    (lambda y, x, k=k: f"={px_of(y, x)}"))
        wb.set(P, d_r0 + sz, cc, f'=INT(100*Studio!$C${6 + k}+0.5)&"%"&IF(Studio!$B${6 + k}=Studio!$F$1," ✓","")')
        cands.append({"r0": d_r0, "c0": cc, "n": sz, "label_row": r_t})
    r_pick = d_r0 + sz + 1
    wb.set(P, r_pick, c_pn, f'="✓ It picked {shape_w} "&Studio!$F$1&", its #"&Studio!$H$1&" choice ("&INT(100*Studio!$G$1+0.5)'
                            f'&"%). The seed\'s random noise decides between close options."')
    r_wt = r_pick + 2
    label(r_wt, c_pn, "How much it listened to each word (share of attention, all layers and heads)")
    bold.append((r_wt, c_pn))
    r_w0 = r_wt + 1
    WN = 7                                       # word cell width (merged, right-aligned)
    for m in range(L):
        r = r_w0 + m
        mean = WATT.ref(m, layers, St, absolute=True)
        on = f"Tokens!$E${1 + m}=1"
        wb.set(P, r, c_pn, f'=IF({on},Tokens!$C${1 + m},"")')
        per_l = '&"/"&'.join(f'INT(100*{WATT.ref(m, l, St, absolute=True)}+0.5)' for l in range(layers))
        top = f"MAX({WATT.col_range(layers, St, absolute=True)})"   # bars relative to the most-heard word
        wb.set(P, r, c_pn + WN, f'=IF({on},REPT("█",INT(20*{mean}/{top}+0.5))&" "&INT(100*{mean}+0.5)&"%   (layers "&{per_l}&")","")')

    # under the sprite: certainty bars (one column per step) on top of the step track
    r_ct = d_r0 + NPX                            # title row right under the display
    cs = CERT.col_range(1, St, absolute=True)
    wb.set(P, r_ct, d_c0, f'="How sure it was at each step (taller = surer). Average "&INT(100*SUM({cs})/{NP}+0.5)'
                          f'&"%, least sure at step "&MATCH(MIN({cs}),{cs},0)&" ("&INT(100*MIN({cs})+0.5)&"%)."')
    bold.append((r_ct, d_c0))
    r_b = r_ct + 1
    wb.add_block("StudioBars", P, r_b, d_c0, BARS, NP)
    if render:
        wb.set(P, r_b, d_c0, Spill(f"=ARRAYFORMULA((MMULT({ON8},{SIR})={sel})*2+(MMULT({ON8},TRANSPOSE({cs}))>=MMULT({LVR},{ONR}))*1)",
                                   BARS, NP))
    r_tr = r_b + BARS
    for k in range(NP):
        wb.set(P, r_tr, d_c0 + k, k < default)
    wb.set(P, r_tr, 2, f'={step_s} ▸"')
    bold.append((r_tr, 2))
    label(r_tr + 1, d_c0, "The step is the furthest ticked box. Tick the next box to go forward, untick the last one to go "
                          f"back, or tick any box to jump. Keyboard: click a box, then → and Space.")
    info = {"overlay": {"r0": d_r0, "c0": c_ov, "n": NPX, "label_row": r_t}, "cands": cands,
            "bars": {"r0": r_b, "c0": d_c0, "rows": BARS, "cols": NP},
            "track": {"r": r_tr, "c0": d_c0, "n": NP}, "tint": TINT, "cur": CUR,
            "pick_row": r_pick, "word_rows": (r_w0, L), "word_cols": (c_pn, WN), "panel_c0": c_pn,
            "bold": bold, "title_rows": [r_t, r_ct], "mask_class": MASK, "steps": NP}
    wb.meta["studio"] = info
    wb.meta["mask_class"] = MASK
    wb.meta["mask_colour"] = MASK_COLOUR
    return info
