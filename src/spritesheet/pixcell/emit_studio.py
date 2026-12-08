"""Studio panels (D-65): explain one inference on the Prompt tab, under the sprite.

Everything here only READS cells the model already computes (Score, Gum, Codes, Pal, attention E/Z, Pixels), so the
model's outputs and every parity check are unchanged, and editing the "patch #" cell recalculates only these panels.

Prompt tab, below the display:
  * filmstrip: the sprite after 8, 16, ... 64 patches (raster order), undrawn patches in the "unknown" colour;
  * certainty: one column sparkline of p(picked shape) at each of the 64 drawing steps;
  * inspector for one patch (input cell): the top-5 shapes the model weighed (drawn in the sprite's colours, with
    probabilities), how much attention each prompt word got (per layer), and an 8x8 heat map of the attention to
    earlier patches next to the sprite as it was at that step.
The computations sit on a "Studio" helper tab. Probabilities are softmax(guided logits / tau) over the shape tokens:
the Score row minus its Gumbel noise row (exact up to one rounding of the noise).
Needs the MMULT build (Gum block) and D-59 attention (Z block); slot models only (palette tokens first).
"""
from .workbook import Block, Spill, Text, Workbook

MASK_COLOUR = "#b9b4c2"   # same "not drawn yet" colour as the v2 filmstrip
FRAMES = 8                 # filmstrip frames (after 8, 16, ... patches for an 8x8 patch grid)
FRAMES_PER_ROW = 4
CAND = 5                   # top-k candidate shapes shown
UP = 2                     # candidate shapes drawn at 2x (a 3x3 shape = 6x6 pixel cells)
DEFAULT_PATCH = 28


def studio_supported(wb: Workbook, cfg) -> bool:
    return "Gum" in wb.blocks and "b0.Z" in wb.blocks


def emit_studio(wb: Workbook, cfg, L: int, T: int, S: int, render: bool, r_top: int, c0: int = 3) -> dict:
    """Emit the Studio helper tab and the Prompt panels starting at row r_top. Returns layout info (also in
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

    # ------------------------------------------------------------------ layout (Prompt rows)
    r_film = r_top + 2
    n_bands = (FRAMES + FRAMES_PER_ROW - 1) // FRAMES_PER_ROW
    r_cert = r_film + n_bands * (NPX + 1) + 1
    r_insp = r_cert + 4
    SEL_IN = f"Prompt!$B${r_insp + 1}"
    r_cand = r_insp + 4                       # caption row (title one row above); shapes below
    r_words = r_cand + Pp * (UP if Pp <= 4 else 1) + 3
    r_heat = r_words + L + 3                   # caption row (title one row above); grids below

    # ------------------------------------------------------------------ Studio helper tab
    # row 1: patch #, token t+1 (Score row), attention row n+1, max, Z, picked code, p(picked), rank
    sel = "Studio!$A$1"
    wb.add_block("Studio.sel", St, 1, 1, 1, 8)
    wb.set(St, 1, 1, f"=MAX(1,MIN({NP},INT(1*{SEL_IN})))")   # D-69: the dropdown stores "01".."64" as text; 1* converts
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

    # ------------------------------------------------------------------ Prompt panels
    def label(r, c, s):
        wb.set(P, r, c, Text(s))
    label(r_top, 2, "How it drew this")
    label(r_top + 1, 2, f"It writes the sprite patch by patch, left to right, top to bottom: {S} colour picks, then {NP} shapes."
          if S else f"It paints the {thing} {unit} by {unit}, left to right, top to bottom: {NP} {unit}s, each picked from {Kp}.")
    film = []
    per = NP // FRAMES
    for f in range(FRAMES):
        band, col = divmod(f, FRAMES_PER_ROW)
        lab = r_film + band * (NPX + 1)
        r0, cc = lab + 1, c0 + col * (NPX + 1)
        upto = (f + 1) * per
        label(lab, cc, f"after {upto} {unit}es" if unit == "patch" else f"after {upto} {unit}s")
        fb = wb.add_block(f"StudioFilm{f + 1}", P, r0, cc, NPX, NPX)
        if render:
            wb.set(P, r0, cc, Spill(f"=ARRAYFORMULA(IF({QR}<={upto},{PXR},{MASK}))", NPX, NPX))
        film.append({"r0": r0, "c0": cc, "n": NPX, "label_row": lab})

    label(r_cert, 2, f"How sure it was at each {unit} (taller = surer)")
    cert_cell = (r_cert + 1, 2)
    if render:
        wb.add_block("StudioView.cert", P, r_cert + 1, 2, 1, 1)
        wb.set(P, r_cert + 1, 2, f'=SPARKLINE({CERT.col_range(1, St, absolute=True)},'
                                 '{"charttype","column";"ymin",0;"ymax",1;"color","#3f8f5c"})')
    cs = CERT.col_range(1, St, absolute=True)
    wb.set(P, r_cert + 2, 2, f'="average "&INT(100*SUM({cs})/{NP}+0.5)&"%; least sure at {unit} "'
                             f'&MATCH(MIN({cs}),{cs},0)&" ("&INT(100*MIN({cs})+0.5)&"%)"')

    label(r_insp, 2, f"Look inside one {unit}: type a {unit} number (1 = top-left, {Gd} = top-right, {NP} = bottom-right)")
    label(r_insp + 1, 1, f"{unit} #")
    wb.set(P, r_insp + 1, 2, Text("%02d" % (DEFAULT_PATCH if S else (2 * Gd // 3) * Gd + Gd // 3 + 1)))
    wb.set(P, r_insp + 2, 2, f'="It picked {shape_w} "&Studio!$F$1&" with "&INT(100*Studio!$G$1+0.5)&"% probability, '
                             f'its #"&Studio!$H$1&" choice (the seed\'s random noise decides between close options)"')
    label(r_cand - 1, 2, f"The {CAND} shapes it weighed most, drawn in this sprite's colours" if Pal is not None
          else f"The {CAND} {unit}s it weighed most")
    cands = []
    for k in range(CAND):
        cc = c0 + k * (Pp * up + 3)
        wb.set(P, r_cand, cc, f'=INT(100*Studio!$C${6 + k}+0.5)&"%"')
        cb = wb.add_block(f"StudioCand{k + 1}", P, r_cand + 1, cc, Pp * up, Pp * up)
        if render:
            px_of = lambda y, x, k=k: f"INDEX({DR},Studio!$B${6 + k}+1,{(y // up) * Pp + x // up + 1})"
            wb.fill(cb, (lambda y, x, k=k: f"=INDEX({PALR},{px_of(y, x)}+1,1)") if PALR else
                    (lambda y, x, k=k: f"={px_of(y, x)}"))
        wb.set(P, r_cand + 1 + Pp * up, cc, f'=IF(Studio!$B${6 + k}=Studio!$F$1,"picked","")')
        cands.append({"r0": r_cand + 1, "c0": cc, "n": Pp * up, "label_row": r_cand})

    label(r_words, 2, "How much it listened to each word (share of attention, average of all layers and heads)")
    for m in range(L):
        r = r_words + 1 + m
        mean = WATT.ref(m, layers, St, absolute=True)
        on = f"Tokens!$E${1 + m}=1"
        wb.set(P, r, 1, f'=IF({on},Tokens!$C${1 + m},"")')
        wb.set(P, r, 2, f'=IF({on},REPT("█",INT(40*{mean}+0.5))&"  "&INT(100*{mean}+0.5)&"%","")')
        per_l = '&"   "&'.join(f'"layer {l + 1}: "&INT(100*{WATT.ref(m, l, St, absolute=True)}+0.5)&"%"'
                                for l in range(layers))
        wb.set(P, r, c0, f'=IF({on},{per_l},"")')

    label(r_heat - 1, 2, f"Where it looked in the picture so far (darker green = more attention; black = this {unit})")
    rs, cs0, ch0 = r_heat + 1, c0, c0 + NPX + 1
    label(r_heat, cs0, f"the {thing} up to this {unit}")
    label(r_heat, ch0, f"attention to earlier {unit}es" if unit == "patch" else f"attention to earlier {unit}s")
    part = wb.add_block("StudioPartial", P, rs, cs0, NPX, NPX)
    heat = wb.add_block("StudioHeat", P, rs, ch0, NPX, NPX)
    if render:
        wb.set(P, rs, cs0, Spill(f"=ARRAYFORMULA(IF({QR}<=Studio!$A$1,{PXR},{MASK}))", NPX, NPX))
        up = f"MMULT(MMULT({UR},{PATT.range(St, absolute=True)}),TRANSPOSE({UR}))"
        wb.set(P, rs, ch0, Spill(f'=ARRAYFORMULA(IF({QR}=Studio!$A$1,-1,IF({QR}<Studio!$A$1,{up},"")))', NPX, NPX))
    info = {"film": film, "cands": cands, "partial": {"r0": rs, "c0": cs0, "n": NPX, "label_row": r_heat},
            "heat": {"r0": rs, "c0": ch0, "n": NPX}, "cert_cell": cert_cell, "sel_cell": (r_insp + 1, 2),
            "word_rows": (r_words + 1, L),
            "title_rows": [r_top, r_cert, r_insp, r_cand - 1, r_words, r_heat - 1], "mask_class": MASK,
            "steps": NP}
    wb.meta["studio"] = info
    wb.meta["mask_class"] = MASK
    wb.meta["mask_colour"] = MASK_COLOUR
    return info
