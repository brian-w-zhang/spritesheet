"""Read attributes back from a Mural tile grid (prompt-adherence scoring) and count broken structures."""
import numpy as np

from .tiles import NAMES

BASE = [n.split("@")[0] for n in NAMES]
THEME = [n.split("@")[1] for n in NAMES]


def attrs_of(grid):
    """Attributes the drawing really shows. Structures count only when intact (a roof on its walls, a tower top on
    its tower, a boat on water ...), so random tiles don't score: a stray tile is not a castle."""
    g = np.asarray(grid)
    H, W = g.shape
    n = [[BASE[x] for x in row] for row in g]
    flat = [x for row in n for x in row]
    at = lambda r, c: n[r][c] if 0 <= r < H and 0 <= c < W else None
    cells = lambda name: [(r, c) for r in range(H) for c in range(W) if n[r][c] == name]
    themes = [THEME[x] for x in g[:2].ravel()]
    time = max(("day", "sunset", "night"), key=themes.count)
    bottom = n[-1]
    ground = max(("grass", "snow", "sand"), key=lambda k: sum(1 for x in bottom if x == ("dirt" if k == "grass" else k)))
    water = bottom.count("waterD") >= 3 and "water" in flat
    subj = set()
    houses = sum(1 for r, c in cells("roofL") if at(r, c + 1) == "roofR" and at(r + 1, c) in ("wallDoor", "wallWin")
                 and at(r + 1, c + 1) in ("wallDoor", "wallWin"))
    if houses:
        subj.add("village" if houses >= 2 else "house")
    towers = sum(1 for r, c in cells("towerTop") if at(r + 1, c) == "tower")
    if towers >= 1 and any(at(r - 1, c) == "battle" for r, c in cells("gate")):
        subj.add("castle")
    ground_ok = lambda r, c: at(r, c) in ("grass", "snow", "sand")
    if any(at(r, c + 1) == "fire" and ground_ok(r + 1, c) and ground_ok(r + 1, c + 1) for r, c in cells("tent")):
        subj.add("tent")
    if any(at(r + 1, c) == "lhBot" and ground_ok(r + 2, c) for r, c in cells("lhTop")):
        subj.add("lighthouse")
    if any(at(r + 1, c) == "water" for r, c in cells("boat")):
        subj.add("boat")
    trees = sum(1 for top, bot in (("treeTop", "treeBot"), ("pineTop", "pineBot"), ("snowPineTop", "pineBot"),
                                   ("cactusTop", "cactusBot")) for r, c in cells(top) if at(r + 1, c) == bot)
    if trees >= 3:
        subj.add("forest")
    peak = any(at(r, c + 1) in ("mtnR", "mtnPkR") and "mtnM" in (at(r + 1, c), at(r + 1, c + 1))
               for r, c in cells("mtnL") + cells("mtnPkL"))
    # Mural 3 read-backs: counts, castle widths, hills and what stands on them
    house_cols = [c for r, c in cells("roofL") if at(r, c + 1) == "roofR" and at(r + 1, c) in ("wallDoor", "wallWin")
                  and at(r + 1, c + 1) in ("wallDoor", "wallWin")]
    boats = sum(1 for r, c in cells("boat") if at(r + 1, c) == "water")
    tent_cols = [c for r, c in cells("tent") if at(r, c + 1) == "fire" and ground_ok(r + 1, c) and ground_ok(r + 1, c + 1)]
    castles = []                       # widths of intact castles: tower .. battlements over a gate .. tower
    for r, c in cells("towerTop"):
        if at(r + 1, c) != "tower":
            continue
        rb = r + 1
        while at(rb, c) == "tower":
            rb += 1
        k = c + 1
        while at(rb - 1, k) in ("stone", "gate"):
            k += 1
        if k > c + 1 and at(rb - 1, k) == "tower" and any(at(rb - 1, x) == "gate" for x in range(c + 1, k)):
            castles.append(k - c + 1)
    surf = {}
    for c in range(W):
        for r in range(H):
            if n[r][c] in ("grass", "snow", "sand", "water"):
                surf[c] = r
                break
    land_rows = [r for c, r in surf.items() if n[r][c] != "water"]
    base = max(land_rows) if land_rows else H          # hills only raise the ground, so the lowest surface is the base
    raised = {c for c, r in surf.items() if r < base and n[r][c] != "water"}
    on_hill = set()
    if len(raised) >= 2:
        if any(c in raised and c + 1 in raised for c in house_cols):
            on_hill.add("house")
        if any(c in raised for c in tent_cols):
            on_hill.add("tent")
        if any(c in raised for r, c in cells("towerTop")):
            on_hill.add("castle")
        if any(c in raised for r, c in cells("lhTop")):
            on_hill.add("lighthouse")
    return {"time": time, "ground": ground, "water": water, "mountains": peak, "trees": trees,
            "subjects": subj, "houses": houses, "boats": boats, "tents": len(tent_cols), "castle_widths": sorted(castles),
            "hill": len(raised) >= 2, "on_hill": on_hill}


PAIRS = [("roofL", "roofR", 0, 1), ("treeTop", "treeBot", 1, 0), ("pineTop", "pineBot", 1, 0),
         ("snowPineTop", "pineBot", 1, 0), ("cactusTop", "cactusBot", 1, 0), ("lhTop", "lhBot", 1, 0),
         ("tent", "fire", 0, 1)]


def broken(grid):
    """Count structural errors: a tile whose required neighbour (below / right) is missing."""
    g = np.asarray(grid)
    H, W = g.shape
    n = [[BASE[x] for x in row] for row in g]
    bad = 0
    for r in range(H):
        for c in range(W):
            for a, b, dr, dc in PAIRS:
                if n[r][c] == a:
                    rr, cc = r + dr, c + dc
                    if not (rr < H and cc < W and n[rr][cc] == b):
                        bad += 1
            if n[r][c] == "roofL" and not (r + 1 < H and n[r + 1][c] in ("wallDoor", "wallWin")):
                bad += 1
    return bad
