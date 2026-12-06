"""Procedural captioned scenes for Mural (side view, G x G tiles). Each scene is sampled from a small set of
attributes (time, ground, water, mountains, subject, extras); the caption names some of them in varied words, and
attributes it does not name are random, so the model learns what each word controls.

scene(rng) → (caption, attrs, tile grid [G, G])"""
import numpy as np

from .tiles import tid

G = 12

TIME_WORDS = {
    "day": ["", "", "on a sunny day", "in the morning", "during the day", "on a clear day"],
    "sunset": ["at sunset", "at dusk", "in the evening", "at sunset", "at dawn"],
    "night": ["at night", "at night", "under the stars", "on a starry night", "under the moon"],
}
GROUND_WORDS = {"grass": ["in a meadow", "in a green field", "on the grass", ""],
                "snow": ["in the snow", "in winter", "on a snowy field", "snowy"],
                "sand": ["in the desert", "in the sand", "on the dunes", "desert"]}
SUBJECT_WORDS = {"house": ["a house", "a small house", "a cottage", "a cabin"],
                 "village": ["a village", "a small village", "houses", "a little town"],
                 "castle": ["a castle", "a stone castle", "a big castle", "a castle"],
                 "tent": ["a tent", "a camp", "a tent and a campfire"],
                 "lighthouse": ["a lighthouse", "a tall lighthouse"],
                 "boat": ["a boat", "a sailboat", "a small boat"],
                 "forest": ["a forest", "a pine forest", "trees", "the woods"],
                 "none": ["a landscape", "a quiet landscape", "a valley", "a scene"]}


def _pick(rng, xs):
    return xs[int(rng.integers(len(xs)))]


def sample_attrs(rng):
    time = _pick(rng, ["day", "day", "sunset", "night"])
    ground = _pick(rng, ["grass", "grass", "snow", "sand"])
    subject = _pick(rng, ["house", "village", "castle", "tent", "lighthouse", "boat", "forest", "none"])
    water = _pick(rng, ["none", "none", "lake", "sea"])
    if subject in ("lighthouse", "boat") and water == "none":
        water = _pick(rng, ["lake", "sea"]) if subject == "boat" else "sea"
    if subject == "lighthouse":
        water = "sea"
    mountains = bool(rng.random() < 0.4)
    clouds = time == "day" and rng.random() < 0.7
    return {"time": time, "ground": ground, "subject": subject, "water": water, "mountains": mountains,
            "clouds": clouds, "trees": bool(rng.random() < 0.5), "many_trees": bool(rng.random() < 0.5),
            "fence": bool(rng.random() < 0.25),
            "flowers": ground == "grass" and rng.random() < 0.35}


def caption(rng, a):
    """Name the subject always, other attributes with some probability; varied order and wording."""
    subj = _pick(rng, SUBJECT_WORDS[a["subject"]])
    parts = []
    ground_w = _pick(rng, GROUND_WORDS[a["ground"]]) if rng.random() < 0.7 else ""
    adjective = ground_w if ground_w in ("snowy", "desert") else ""
    if adjective:
        ground_w = ""
        if subj.startswith("a "):
            subj = f"a {adjective} {subj[2:]}"
        else:
            subj = f"{adjective} {subj}"
    if a["water"] == "lake" and rng.random() < 0.85:
        parts.append(_pick(rng, ["by a lake", "by the lake", "near a lake"]) if a["subject"] != "boat" else
                     _pick(rng, ["on a lake", "on the lake"]))
    if a["water"] == "sea" and rng.random() < 0.85:
        parts.append(_pick(rng, ["by the sea", "on the coast", "by the ocean", "on the beach"]) if a["subject"] != "boat"
                     else _pick(rng, ["on the sea", "at sea", "on the ocean"]))
    if a["trees"] and a["subject"] not in ("forest", "boat") and rng.random() < 0.6:
        many = a.get("many_trees")
        parts.append(_pick(rng, ["in the forest", "in the woods", "in a pine forest"] if many else
                                ["with trees", "among the trees", "with a few trees"]) if a["ground"] != "sand" else
                     _pick(rng, ["with cactuses", "among the cactuses"]))
        a["trees_named"] = True
    if a["mountains"] and rng.random() < 0.8:
        parts.append(_pick(rng, ["in the mountains", "with mountains", "near the mountains", "below the mountains"]))
    if ground_w:
        parts.append(ground_w)
    tw = _pick(rng, TIME_WORDS[a["time"]]) if rng.random() < 0.85 else ""
    if tw:
        parts.append(tw)
    rng.shuffle(parts)
    words = " ".join([subj] + parts).split()
    return " ".join(words[:12])


def build_grid(rng, a):
    t = a["time"]
    g = np.zeros((G, G), np.int64)
    hor = int(rng.integers(8, 10))                      # first ground row
    # sky bands
    for r in range(G):
        g[r, :] = tid("sky1" if r < 2 else "sky2" if r < 4 else "sky3", t)
    if t == "night":
        for _ in range(int(rng.integers(4, 9))):
            r, c = int(rng.integers(0, 4)), int(rng.integers(0, G))
            g[r, c] = tid("star1" if r < 2 else "star2", t)
        g[int(rng.integers(0, 2)), int(rng.integers(1, G - 1))] = tid("moon", t)
    else:
        g[int(rng.integers(0, 2)), int(rng.integers(1, G - 1))] = tid("sun", t)
        if a["clouds"] or (t == "sunset" and rng.random() < 0.5):
            for _ in range(int(rng.integers(1, 3))):
                c = int(rng.integers(0, G - 1))
                g[int(rng.integers(2, 4)), c:c + 2] = [tid("cloudL", t), tid("cloudR", t)]
    # mountains: triangles standing on the horizon
    if a["mountains"]:
        c = int(rng.integers(-1, 3))
        while c < G:
            h = int(rng.integers(2, 4))
            snowcap = a["ground"] == "snow" or h == 3 and rng.random() < 0.6
            for k in range(h):              # row hor-1-k: width grows downward
                r = hor - h + k
                left, right = c + (h - 1 - k), c + h + k
                for cc in range(left, right + 1):
                    if 0 <= cc < G:
                        if cc == left:
                            nm = "mtnPkL" if k == 0 and snowcap else "mtnL"
                        elif cc == right:
                            nm = "mtnPkR" if k == 0 and snowcap else "mtnR"
                        else:
                            nm = "mtnM"
                        g[r, cc] = tid(nm, t)
            c += 2 * h + int(rng.integers(0, 3))
    # ground + water
    surf = {"grass": "grass", "snow": "snow", "sand": "sand"}[a["ground"]]
    fill = {"grass": "dirt", "snow": "snow", "sand": "sand"}[a["ground"]]
    wcols = set()
    if a["water"] == "sea":
        w0 = int(rng.integers(5, 8))
        wcols = set(range(w0, G)) if rng.random() < 0.5 else set(range(0, G - w0))
    elif a["water"] == "lake":
        w = int(rng.integers(3, 6))
        c0 = int(rng.integers(1, G - w))
        wcols = set(range(c0, c0 + w))
    for c in range(G):
        for r in range(hor, G):
            if c in wcols:
                g[r, c] = tid("water" if r == hor else "waterD", t)
            else:
                g[r, c] = tid(surf if r == hor else fill, t)
    land = [c for c in range(G) if c not in wcols]
    used = set(wcols)

    sky_ids = {tid(n, t) for n in ("sky1", "sky2", "sky3")}

    def free(c0, w, h=3):
        """columns c0..c0+w-1 unused and open sky for h rows above the surface (no object in front of a mountain)"""
        return all(0 <= c < G and c not in used and all(g[hor - 1 - k, c] in sky_ids for k in range(h))
                   for c in range(c0, c0 + w))

    def place(cols_tiles):
        for c, col in cols_tiles:
            for k, nm in enumerate(col):       # col listed bottom-up, from the row above the surface
                if nm:
                    g[hor - 1 - k, c] = tid(nm, t)
            used.add(c)

    def spot(w):
        opts = [c for c in land if free(c, w)]
        return _pick(rng, opts) if opts else None

    sub = a["subject"]
    n0 = len(used)
    houses = trees_placed = 0
    if sub in ("house", "village"):
        for _ in range(1 if sub == "house" else int(rng.integers(2, 4))):
            c = spot(2)
            if c is None:
                break
            houses += 1
            place([(c, ["wallDoor" if rng.random() < 0.5 else "wallWin", "roofL"]),
                   (c + 1, ["wallWin", "roofR"])])
    elif sub == "castle":
        c = spot(4) if spot(4) is not None else spot(3)
        if c is not None:
            w = 4 if free(c, 4) else 3
            cols = [(c, ["tower", "tower", "towerTop"])]
            for k in range(1, w - 1):
                cols.append((c + k, ["gate" if k == 1 else "stone", "battle"]))
            cols.append((c + w - 1, ["tower", "tower", "towerTop"]))
            place(cols)
    elif sub == "tent":
        c = spot(2)
        if c is not None:
            place([(c, ["tent"]), (c + 1, ["fire"])])
    elif sub == "lighthouse":
        edge = [c for c in land if (c - 1 in wcols or c + 1 in wcols) and free(c, 1)]
        c = _pick(rng, edge) if edge else spot(1)
        if c is not None:
            place([(c, ["lhBot", "lhTop"])])
    elif sub == "boat" and wcols:
        ok = [c for c in sorted(wcols) if g[hor - 1, c] in sky_ids]
        c = _pick(rng, ok or sorted(wcols))
        g[hor - 1, c] = tid("boat", t)
    a["placed"] = (sub == "none" or len(used) > n0 or (sub == "boat" and bool(wcols))) and (sub != "village" or houses >= 2)
    trees = a["trees"] or sub == "forest"
    if trees:
        n = int(rng.integers(5, 9)) if sub == "forest" else int(rng.integers(4, 7)) if a["many_trees"] else int(rng.integers(1, 4))
        for _ in range(n):
            c = spot(1)
            if c is None:
                break
            trees_placed += 1
            if a["ground"] == "sand":
                place([(c, ["cactusBot", "cactusTop"])])
            elif a["ground"] == "snow" or sub == "forest" and rng.random() < 0.5:
                place([(c, ["pineBot", "snowPineTop" if a["ground"] == "snow" else "pineTop"])])
            else:
                place([(c, ["treeBot", "treeTop"])])
    a["trees_placed"] = trees_placed
    if sub == "forest":
        a["placed"] = trees_placed >= 3
    extras = []
    if a["fence"] and a["ground"] != "sand":
        extras += ["fence"] * int(rng.integers(1, 3))
    if a["flowers"]:
        extras += ["flowers"] * int(rng.integers(1, 3))
    if a["ground"] == "snow" and rng.random() < 0.3:
        extras.append("snowman")
    if rng.random() < 0.3:
        extras.append("rock")
    for nm in extras:
        c = spot(1)
        if c is not None:
            place([(c, [nm])])
    return g


def scene(rng):
    """Rejection-samples until the named subject is drawn (a village needs 2+ houses, a forest 3+ trees)."""
    while True:
        a = sample_attrs(rng)
        g = build_grid(rng, a)
        if a["placed"]:
            c = caption(rng, a)
            if a.get("trees_named") and a["trees_placed"] < (3 if a["many_trees"] else 1):
                continue                       # the caption names trees the scene could not fit
            return c, a, g
