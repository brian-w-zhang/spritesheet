"""Mural generator and adherence detector (D-66): generated scenes are intact and show what their caption names;
random tile grids score near nothing (the detector needs intact structures, not stray tiles)."""
import numpy as np

from spritesheet.mural import detect, scene as S, tiles as TL


def test_generator_draws_what_it_names():
    rng = np.random.default_rng(0)
    for _ in range(300):
        cap, a, g = S.scene(rng)
        d = detect.attrs_of(g)
        assert detect.broken(g) == 0, cap
        assert d["time"] == a["time"] and d["ground"] == a["ground"], cap
        if a["subject"] != "none":
            assert a["subject"] in d["subjects"] or (a["subject"] == "house" and "village" in d["subjects"]), cap
        if a["mountains"]:
            assert d["mountains"], cap


def test_random_tiles_show_no_structures():
    rng = np.random.default_rng(1)
    found = sum(len(detect.attrs_of(rng.integers(0, len(TL.NAMES), (S.G, S.G)))["subjects"]) for _ in range(200))
    assert found <= 20  # chance level (~6% of grids); the eval reports a shuffled-caption baseline beside it
