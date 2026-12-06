"""Mural tile set (original art, 8x8 px). Each tile is drawn once with colour ROLES; themes (day / sunset / night)
map roles to colours. Tiles that show sky behind them ('.') get one variant per theme, ground tiles one per
light level (day+sunset share colours, night is dark), so every (tile, theme) pair is one token."""
import numpy as np

P = 8
THEMES = ("day", "sunset", "night")

# ---- base colours (day). Night colours are derived (darkened, blue-shifted) except light sources.
ROLE = {
    "G": "#5fae4e", "g": "#3f8a3e", "D": "#8a5a3b", "d": "#6b4430",          # grass, dirt
    "W": "#f4f7fb", "w": "#c9d6e6",                                           # snow
    "Y": "#e9cf8f", "y": "#cfad6a",                                           # sand
    "B": "#3f7fc4", "b": "#8cc3ee", "n": "#2d5f9e",                           # water
    "T": "#4f9a45", "t": "#2f6e33", "K": "#7a4b2e",                           # tree canopy, trunk/wood
    "P": "#2f6b4a", "p": "#1f4f37",                                           # pine
    "M": "#8d8aa8", "N": "#6e6a8c",                                           # mountain
    "H": "#efe2c4", "R": "#c4493d", "r": "#93342d", "L": "#a9d6f0",           # house wall, roof, window
    "C": "#a6a3ad", "X": "#7c7986", "F": "#d8433b",                           # castle stone, flag
    "Q": "#5d9a3c", "q": "#3f7429",                                           # cactus
    "f": "#e36f9c", "e": "#f4d35e",                                           # flowers
    "s": "#ffe066", "o": "#f7b538",                                           # sun
    "c": "#ffffff", "v": "#dfe9f3",                                           # cloud
    "z": "#fff3b0", "*": "#fff6cc", "u": "#ff8f3a",                           # moon, star, fire
}
GLOW = {"L": "#ffd25a", "z": "#fff3b0", "*": "#fff6cc", "u": "#ff8f3a", "e": "#f4d35e", "s": "#ffe066", "o": "#f7b538"}
SUNSET_OVR = {"c": "#ffc2a8", "v": "#f59f8b", "s": "#ffb347", "o": "#f2734a"}
SKY = {   # gradient top -> low (the low band is what objects stand in front of)
    "day": ("#6fb6ea", "#8ccaf0", "#b3def5"),
    "sunset": ("#5b4a8b", "#c46a7f", "#f6a96b"),
    "night": ("#0f1530", "#18224a", "#243263"),
}


def _mix(a, b, t):
    a = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def colour(role, theme):
    if theme == "night":
        return GLOW[role] if role in GLOW and role not in "so" else _mix(ROLE[role], "#141b3a", 0.58)
    if theme == "sunset":
        return SUNSET_OVR.get(role) or _mix(ROLE[role], "#ff9a55", 0.12)
    return ROLE[role]


# ---- art: 8 rows x 8 chars; '.' = sky (low band) behind the object, '1'/'2'/'3' = sky gradient bands
ART = {
    # sky
    "sky1": ["1" * 8] * 8, "sky2": ["2" * 8] * 8, "sky3": ["3" * 8] * 8,
    "star1": ["11111111", "11111111", "111*1111", "11***111", "111*1111", "11111111", "111111*1", "11111111"],
    "star2": ["22222222", "2*222222", "22222222", "22222222", "22222*22", "2222***2", "22222*22", "22222222"],
    "sun": ["11oooo11", "1osssso1", "osssssso", "osssssso", "osssssso", "osssssso", "1osssso1", "11oooo11"],
    "moon": ["11zzz111", "1zzz1111", "zzz11111", "zzz11111", "zzz11111", "zzzz1111", "1zzzz111", "11zzz111"],
    "cloudL": ["22222222", "22222ccc", "222cccccc"[:8], "22cccccc", "2ccccccc", "cccccccc", "vvvvvvvv", "22222222"],
    "cloudR": ["22222222", "cc222222", "cccc2222", "ccccc222", "cccccc22", "ccccccc2", "vvvvvvv2", "22222222"],
    # mountains (stand in the low sky band)
    "mtnL": [".......M", "......MM", ".....MMM", "....MMMM", "...MMMMM", "..MMMMMM", ".MMMMMMM", "MMMMMMMM"],
    "mtnR": ["N.......", "NN......", "NNN.....", "NNNN....", "NNNNN...", "NNNNNN..", "NNNNNNN.", "NNNNNNNN"],
    "mtnPkL": [".......W", "......WW", ".....WWW", "....WWMM", "...WMMMM", "..MMMMMM", ".MMMMMMM", "MMMMMMMM"],
    "mtnPkR": ["w.......", "ww......", "www.....", "NNww....", "NNNNw...", "NNNNNN..", "NNNNNNN.", "NNNNNNNN"],
    "mtnM": ["MMMMNNNN"] * 8,
    # ground surface + fill
    "grass": ["GGGGGGGG", "GgGGGgGG", "gDggDggg", "DDDDDDDD", "DDdDDDDD", "DDDDDdDD", "DdDDDDDD", "DDDDDDDD"],
    "dirt": ["DDDDDDDD", "DDdDDDDD", "DDDDDDdD", "DDDDDDDD", "dDDDDDDD", "DDDDdDDD", "DDDDDDDD", "DdDDDDDD"],
    "snow": ["WWWWWWWW", "WWWwWWWW", "wWWWWWwW", "WWWWWWWW", "WWwWWWWW", "WWWWWwWW", "WWWWWWWW", "wWWWWWWW"],
    "sand": ["YYYYYYYY", "YYyYYYYY", "YYYYYYyY", "YYYYYYYY", "yYYYYYYY", "YYYYyYYY", "YYYYYYYY", "YyYYYYYY"],
    "water": ["bbBBBBbb", "BBBBBBBB", "BBnBBBBB", "BBBBBnBB", "BBBBBBBB", "nBBBBBBB", "BBBBnBBB", "BBBBBBBB"],
    "waterD": ["BBBBBBBB", "BBnBBBBB", "BBBBBnBB", "nBBBBBBB", "BBBBnBBB", "BBnBBBBB", "BBBBBBnB", "BBBBBBBB"],
    # objects on the ground (bottom row touches the surface)
    "treeTop": ["..TTTT..", ".TTTTTT.", "TTTtTTTT", "TTTTTTtT", "TtTTTTTT", "TTTTTtTT", ".TTTTTT.", "..tTTt.."],
    "treeBot": ["...KK...", "...KK...", "...KK...", "...KK...", "...KK...", "...KK...", "..KKKK..", "..KKKK.."],
    "pineTop": ["...PP...", "...PP...", "..PPPP..", "..PPpP..", ".PPPPPP.", ".PpPPPP.", "PPPPPPpP", "PPPPPPPP"],
    "pineBot": ["..PPPP..", ".PPPPpP.", "PPpPPPPP", "PPPPPPPP", "...KK...", "...KK...", "...KK...", "..KKKK.."],
    "snowPineTop": ["...WW...", "...PW...", "..WWPP..", "..PPWW..", ".WWPPPP.", ".PPWWPP.", "WWPPPWWP", "PPPPPPPP"],
    "roofL": [".......R", "......RR", ".....RRR", "....RRRR", "...RRRRR", "..RRRRRR", ".RRRRRRR", "rrrrrrrr"],
    "roofR": ["R.......", "RR......", "RRR.....", "RRRR....", "RRRRR...", "RRRRRR..", "RRRRRRR.", "rrrrrrrr"],
    "wallDoor": ["HHHHHHHH", "HHHHHHHH", "HHKKKHHH", "HHKKKHHH", "HHKKKHHH", "HHKKeHHH", "HHKKKHHH", "HHKKKHHH"],
    "wallWin": ["HHHHHHHH", "HHHHHHHH", "HKKKKHHH", "HKLLKHHH", "HKLLKHHH", "HKKKKHHH", "HHHHHHHH", "HHHHHHHH"],
    "towerTop": ["F.......", "FF......", "K.......", "C.C.C.C.", "CCCCCCCC", "CXCCCCXC", "CCCCCCCC", "CCCXCCCC"],
    "battle": ["........", "........", "........", "C.C.C.C.", "CCCCCCCC", "CCXCCCCC", "CCCCCXCC", "CCCCCCCC"],
    "tower": ["CCCCCCCC", "CCXCCCCC", "CCCKKCCC", "CCCLLCCC", "CCCKKCXC", "CXCCCCCC", "CCCCCCCC", "CCCCXCCC"],
    "gate": ["CCCCCCCC", "CCXCCCCC", "CCKKKKCC", "CKKKKKKC", "CKKKKKKC", "CKKKKKKC", "CKKKKKKC", "CKKKKKKC"],
    "stone": ["CCCCCCCC", "CCXCCCCC", "CCCCCCXC", "CCCCCCCC", "XCCCCCCC", "CCCCXCCC", "CCCCCCCC", "CCXCCCCC"],
    "cactusTop": ["...QQ...", "..QQqQ..", "..QQqQ..", "Q.QQqQ..", "Q.QQqQ.Q", "QQQQqQ.Q", "..QQqQQQ", "..QQqQ.."],
    "cactusBot": ["..QQqQ..", "..QQqQ..", "..QQqQ..", "..QQqQ..", "..QQqQ..", "..QQqQ..", "..QQqQ..", "..QQqQ.."],
    "rock": ["........", "........", "........", "...CCC..", "..CCCCC.", ".CCXCCCC", ".CCCCXCC", "CCCCCCCC"],
    "flowers": ["........", "........", "........", ".f...e..", "fef.efe.", ".f.G.e.f", ".G.G.G.e", "GGGGGGGG"],
    "fence": ["........", "........", "K..K..K.", "KKKKKKKK", "K..K..K.", "KKKKKKKK", "K..K..K.", "K..K..K."],
    "tent": ["........", "...R....", "..RRr...", "..RRrr..", ".RRRrrr.", ".RRKKrr.", "RRRKKrrr", "RRRKKrrr"],
    "fire": ["........", "........", "...u....", "..uue...", "..ueeu..", ".uueeuu.", "..KuuK..", ".KK..KK."],
    "boat": ["...H....", "...HH...", "...HHH..", "...HHHH.", "...K....", "KKKKKKKK", ".KKKKKK.", "bbKKKKbb"],
    "lhTop": ["...RR...", "..RRRR..", "..LLLL..", "..HHHH..", "..RRRR..", "..RRRR..", "..HHHH..", "..HHHH.."],
    "lhBot": ["..RRRR..", "..RRRR..", "..HHHH..", "..HHHH..", ".RRRRRR.", ".RRKRRR.", ".HHKHHH.", "HHHHHHHH"],
    "snowman": ["...WW...", "..WKWW..", "..WWWW..", "...WW...", "..WWWW..", ".WWKWWW.", ".WWWWWW.", "..WWWW.."],
}
SKY_TILES = {"sky1", "sky2", "sky3", "star1", "star2", "sun", "moon", "cloudL", "cloudR"}
GROUND = {"grass", "dirt", "snow", "sand", "water", "waterD", "stone", "wallDoor", "wallWin", "gate", "tower"}
NIGHT_ONLY = {"moon", "star1", "star2"}
NO_NIGHT = {"sun", "cloudL", "cloudR"}


def build():
    """→ names [Kp] (e.g. "grass@day"), D [Kp, 64] class ids, palette [K] hex (class i+1 = palette[i])."""
    pal, idx = [], {}

    def cls(hexc):
        if hexc not in idx:
            idx[hexc] = len(pal) + 1
            pal.append(hexc)
        return idx[hexc]
    names, D = [], []
    for name, art in ART.items():
        assert len(art) == P and all(len(r) == P for r in art), name
        if name in GROUND:
            themes = ("day", "night")                   # sunset shares the day colours on the ground
        elif name in NIGHT_ONLY:
            themes = ("night",)
        elif name in NO_NIGHT:
            themes = ("day", "sunset")
        else:
            themes = THEMES
        for th in themes:
            sky = SKY[th]
            px = []
            for row in art:
                for ch in row:
                    if ch == ".":
                        px.append(cls(sky[2]))
                    elif ch in "123":
                        px.append(cls(sky[int(ch) - 1]))
                    else:
                        px.append(cls(colour(ch, th)))
            names.append(f"{name}@{th}")
            D.append(px)
    return names, np.array(D, np.int64), pal


def theme_of(tile_theme, scene_theme):
    """Which variant a tile uses in a scene of scene_theme."""
    return tile_theme


NAMES, D, PALETTE = build()
INDEX = {n: i for i, n in enumerate(NAMES)}


def tid(name, theme):
    for th in (theme, "day" if theme == "sunset" else theme):
        if f"{name}@{th}" in INDEX:
            return INDEX[f"{name}@{th}"]
    raise KeyError((name, theme))


def render(grid):
    """tile ids [H, W] → class ids [H*P, W*P]."""
    g = np.asarray(grid)
    H, W = g.shape
    return D[g].reshape(H, W, P, P).transpose(0, 2, 1, 3).reshape(H * P, W * P)


def rgb(classes):
    lut = np.array([[216, 212, 221]] + [[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in PALETTE], np.uint8)
    return lut[np.asarray(classes)]
