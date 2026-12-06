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
                 "castle": ["a castle", "a stone castle", "a castle", "a fortress"],
                 "tent": ["a tent", "a camp", "a tent and a campfire"],
                 "lighthouse": ["a lighthouse", "a tall lighthouse"],
                 "boat": ["a boat", "a sailboat", "a small boat"],
                 "forest": ["a forest", "a pine forest", "trees", "the woods"],
                 "none": ["a landscape", "a quiet landscape", "a valley", "a scene"]}


NUM = {2: "two", 3: "three", 4: "four"}
HILL_WORDS = ["on a hill", "on a hilltop", "on the hill", "on a hill"]
# second subject (Mural 3): what can stand beside the main one, and how the caption joins them
SECOND = {"house": ["a house", "a cottage", "a cabin"], "castle": ["a castle", "a stone castle"],
          "tent": ["a tent", "a camp"], "village": ["a village", "a few houses"], "lighthouse": ["a lighthouse"],
          "boat": ["a boat", "a sailboat"]}
JOIN = ["and", "and", "next to", "beside"]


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
            "flowers": ground == "grass" and rng.random() < 0.35,
            # Mural 3: hills, counts, castle size, a second subject
            "hill": subject in ("house", "village", "castle", "tent", "lighthouse") and rng.random() < 0.3,
            "count": int(rng.integers(2, 4)) if subject in ("boat", "tent") and rng.random() < 0.4 else
                     int(rng.integers(2, 5)) if subject == "village" else 1,
            "castle_w": int(rng.integers(3, 6)),
            "subject2": _second(rng, subject, water)}


def _second(rng, subject, water):
    if subject in ("forest", "none") or rng.random() >= 0.3:
        return None
    opts = [k for k in ("house", "castle", "tent", "village", "lighthouse", "boat") if k != subject
            and not ({k, subject} <= {"house", "village"}) and (k != "lighthouse" or water == "sea")
            and (k != "boat" or water != "none")]
    return _pick(rng, opts) if opts else None


def caption(rng, a):
    """Name the subject always, other attributes with some probability; varied order and wording.
    Mural 3: counts ("two houses"), castle size, "on a hill", and a second subject ("... and a tent")."""
    sub, n = a["subject"], a.get("houses_placed", 1) if a["subject"] == "village" else a.get("count_placed", 1)
    if sub == "village" and rng.random() < 0.5:
        subj = f"{NUM[n]} houses"
        a["count_named"] = n
    elif sub in ("boat", "tent") and n >= 2:
        subj = _pick(rng, [f"{NUM[n]} {sub}s", f"{NUM[n]} {sub}s", f"a few {sub}s" if n >= 3 else f"two {sub}s"])
        a["count_named"] = n if "few" not in subj else -3
    elif sub == "castle" and a.get("castle_placed_w") in (3, 5) and rng.random() < 0.75:
        subj = _pick(rng, ["a small castle", "a little castle"] if a["castle_placed_w"] == 3 else
                     ["a big castle", "a large castle", "a huge castle"])
        a["size_named"] = "small" if a["castle_placed_w"] == 3 else "big"
    else:
        subj = _pick(rng, SUBJECT_WORDS[sub])
    parts = []
    ground_w = _pick(rng, GROUND_WORDS[a["ground"]]) if rng.random() < 0.7 else ""
    adjective = ground_w if ground_w in ("snowy", "desert") else ""
    if adjective and not subj.split()[0] in NUM.values():
        ground_w = ""
        if subj.startswith("a "):
            subj = f"a {adjective} {subj[2:]}"
        else:
            subj = f"{adjective} {subj}"
    elif adjective:
        ground_w = _pick(rng, ["in the snow", "in winter"] if adjective == "snowy" else ["in the desert", "in the sand"])
    head = [subj]
    if a.get("hill_placed") and rng.random() < 0.85:
        head.append(_pick(rng, HILL_WORDS))
        a["hill_named"] = True
    if a.get("subject2_placed"):
        head.append(_pick(rng, JOIN) + " " + _pick(rng, SECOND[a["subject2"]]))
        a["subject2_named"] = True
    if a["water"] == "lake" and rng.random() < 0.85:
        parts.append(_pick(rng, ["by a lake", "by the lake", "near a lake"]) if sub != "boat" else
                     _pick(rng, ["on a lake", "on the lake"]))
    if a["water"] == "sea" and rng.random() < 0.85:
        parts.append(_pick(rng, ["by the sea", "on the coast", "by the ocean", "on the beach"]) if sub != "boat"
                     else _pick(rng, ["on the sea", "at sea", "on the ocean"]))
    if a["trees"] and sub not in ("forest", "boat") and rng.random() < 0.6:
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
    # at most 12 words (the model's prompt length): drop whole trailing phrases, never cut one in half
    out = list(head) + parts
    while len(" ".join(out).split()) > 12 and len(out) > 1:
        out.pop()
    if len(" ".join(out).split()) > 12:
        out = [" ".join(" ".join(out).split()[:12])]
    return " ".join(" ".join(out).split())


def build_grid(rng, a):
    t = a["time"]
    g = np.zeros((G, G), np.int64)
    hor = int(rng.integers(7, 10))                      # first ground row (Mural 3: 7-9, was 8-9)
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
    top = {c: hor for c in range(G)}                    # surface row per column (a hill raises it)
    sky_ids = {tid(n, t) for n in ("sky1", "sky2", "sky3")}

    def free(c0, w, h=3):
        """columns c0..c0+w-1 unused, on one level, with open sky for h rows above the surface"""
        cols = range(c0, c0 + w)
        if not all(0 <= c < G for c in cols) or len({top[c] for c in cols}) != 1:
            return False
        return all(c not in used and all(top[c] - 1 - k >= 0 and g[top[c] - 1 - k, c] in sky_ids for k in range(h))
                   for c in cols)

    def place(cols_tiles):
        for c, col in cols_tiles:
            for k, nm in enumerate(col):       # col listed bottom-up, from the row above the surface
                if nm:
                    g[top[c] - 1 - k, c] = tid(nm, t)
            used.add(c)

    def spot(w, within=None, h=3):
        opts = [c for c in (within if within is not None else land) if free(c, w, h)]
        return _pick(rng, opts) if opts else None

    sub = a["subject"]
    width = {"house": 2, "village": 2 * a["count"] + 1, "castle": a["castle_w"], "tent": 2 * a["count"] + 1,
             "lighthouse": 1, "forest": 4}.get(sub, 2)
    # a hill: a raised plateau (1-2 rows) on land, wide enough for the subject, in open sky
    hill_cols = None
    if a["hill"]:
        hh, hw = int(rng.integers(1, 3)), min(G - 1, width + int(rng.integers(1, 3)))
        opts = [c for c in range(0, G - hw + 1) if all(cc in land and cc not in used for cc in range(c, c + hw))
                and all(g[hor - 1 - k, cc] in sky_ids for cc in range(c, c + hw) for k in range(hh + 3))]
        if opts:
            c0 = _pick(rng, opts)
            hill_cols = list(range(c0, c0 + hw))
            for c in hill_cols:
                for r in range(hor - hh, hor + 1):
                    g[r, c] = tid(surf if r == hor - hh else fill, t)
                top[c] = hor - hh
    within = hill_cols
    n0 = len(used)
    houses = placed_n = 0
    castle_w = 0
    if sub in ("house", "village"):
        for _ in range(1 if sub == "house" else a["count"]):
            c = spot(2, within)
            if c is None:
                break
            houses += 1
            place([(c, ["wallDoor" if rng.random() < 0.5 else "wallWin", "roofL"]),
                   (c + 1, ["wallWin", "roofR"])])
    elif sub == "castle":
        for w in (a["castle_w"], 4, 3):
            c = spot(w, within, h=4 if w == 5 else 3)
            if c is not None:
                castle_w = w
                tall = 3 if w == 5 else 2               # a big castle has taller towers
                cols = [(c, ["tower"] * tall + ["towerTop"])]
                for k in range(1, w - 1):
                    cols.append((c + k, ["gate" if k == (w - 1) // 2 else "stone", "battle"]))
                cols.append((c + w - 1, ["tower"] * tall + ["towerTop"]))
                place(cols)
                break
    elif sub == "tent":
        for _ in range(a["count"]):
            c = spot(2, within)
            if c is None:
                break
            placed_n += 1
            place([(c, ["tent"]), (c + 1, ["fire"])])
    elif sub == "lighthouse":
        pool = within if within is not None else land
        edge = [c for c in pool if (c - 1 in wcols or c + 1 in wcols) and free(c, 1)]
        c = _pick(rng, edge) if edge else spot(1, within)
        if c is not None:
            place([(c, ["lhBot", "lhTop"])])
    elif sub == "boat" and wcols:
        ok = [c for c in sorted(wcols) if g[hor - 1, c] in sky_ids]
        rng.shuffle(ok)
        for c in ok[:a["count"]]:
            if any(abs(c - d) < 2 for d in [x for x in range(G) if g[hor - 1, x] == tid("boat", t)]):
                continue
            g[hor - 1, c] = tid("boat", t)
            placed_n += 1
    a["houses_placed"], a["count_placed"], a["castle_placed_w"] = houses, placed_n, castle_w
    a["hill_placed"] = hill_cols is not None and (len(used) > n0 or sub == "forest")
    a["placed"] = (sub == "none" or len(used) > n0 or (sub == "boat" and placed_n > 0)) and (sub != "village" or houses >= 2)
    if a["hill"] and hill_cols is None:
        a["placed"] = False                             # asked for a hill that did not fit: resample
    # second subject, anywhere else on land / water
    a["subject2_placed"] = False
    s2 = a.get("subject2")
    if s2 and a["placed"]:
        k0 = len(used)
        if s2 in ("house", "village"):
            nh = 1 if s2 == "house" else 2
            for _ in range(nh):
                c = spot(2)
                if c is None:
                    break
                place([(c, ["wallDoor" if rng.random() < 0.5 else "wallWin", "roofL"]), (c + 1, ["wallWin", "roofR"])])
            a["subject2_placed"] = len(used) - k0 >= 2 * nh
        elif s2 == "castle":
            c = spot(3)
            if c is not None:
                place([(c, ["tower", "tower", "towerTop"]), (c + 1, ["gate", "battle"]), (c + 2, ["tower", "tower", "towerTop"])])
                a["subject2_placed"] = True
        elif s2 == "tent":
            c = spot(2)
            if c is not None:
                place([(c, ["tent"]), (c + 1, ["fire"])])
                a["subject2_placed"] = True
        elif s2 == "lighthouse":
            edge = [c for c in land if (c - 1 in wcols or c + 1 in wcols) and free(c, 1)]
            if edge:
                place([(_pick(rng, edge), ["lhBot", "lhTop"])])
                a["subject2_placed"] = True
        elif s2 == "boat":
            ok = [c for c in sorted(wcols) if g[hor - 1, c] in sky_ids]
            if ok:
                g[hor - 1, _pick(rng, ok)] = tid("boat", t)
                a["subject2_placed"] = True
        if not a["subject2_placed"]:
            a["placed"] = False                         # named two subjects but only one fit: resample
    trees_placed = 0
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
        a["placed"] = a["placed"] and trees_placed >= 3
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
