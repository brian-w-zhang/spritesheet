"""Read attributes back from a Mural tile grid (prompt-adherence scoring) and count broken structures."""
import numpy as np

from .tiles import NAMES

BASE = [n.split("@")[0] for n in NAMES]
THEME = [n.split("@")[1] for n in NAMES]


def attrs_of(grid):
    g = np.asarray(grid)
    names = [[BASE[x] for x in row] for row in g]
    flat = [n for row in names for n in row]
    themes = [THEME[x] for x in g[:2].ravel()]
    time = "night" if "night" in themes else ("sunset" if themes.count("sunset") > themes.count("day") else "day")
    bottom = names[-1]
    ground = max(("grass", "snow", "sand"), key=lambda k: sum(1 for n in bottom if n == ("dirt" if k == "grass" else k)))
    water = "waterD" in bottom
    subj = set()
    if "roofL" in flat or "wallWin" in flat:
        subj.add("village" if flat.count("roofL") >= 2 else "house")
    if "towerTop" in flat or "gate" in flat:
        subj.add("castle")
    if "tent" in flat:
        subj.add("tent")
    if "lhTop" in flat or "lhBot" in flat:
        subj.add("lighthouse")
    if "boat" in flat:
        subj.add("boat")
    if sum(flat.count(k) for k in ("treeTop", "pineTop", "snowPineTop", "cactusTop")) >= 3:
        subj.add("forest")
    return {"time": time, "ground": ground, "water": water, "mountains": any(n.startswith("mtn") for n in flat),
            "subjects": subj}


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
