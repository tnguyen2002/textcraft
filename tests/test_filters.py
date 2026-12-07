import json
from pathlib import Path

from dsl.api import Grid
from filters import check_build

EXAMPLES = Path(__file__).resolve().parent.parent / "render" / "examples"


def build(fn) -> dict:
    g = Grid(64)
    fn(g)
    return g.to_build()


def house(g):
    g.safeFill(20, 0, 20, 30, 0, 28, "cobblestone")
    for x in (20, 30):
        g.safeFill(x, 1, 20, x, 5, 28, "oak_planks")
    for z in (20, 28):
        g.safeFill(20, 1, z, 30, 5, z, "oak_planks")
    for i in range(5):                                  # gable roof with a 1-block overhang, planks in the ends
        g.safeFill(19, 6 + i, 19 + i, 31, 6 + i, 19 + i, "spruce_stairs", {"blockStates": {"facing": "south"}})
        g.safeFill(19, 6 + i, 29 - i, 31, 6 + i, 29 - i, "spruce_stairs", {"blockStates": {"facing": "north"}})
        for x in (20, 30):
            g.safeFill(x, 6 + i, 20 + i, x, 6 + i, 28 - i, "oak_planks", {"mode": "keep"})
    g.safeFill(19, 11, 24, 31, 11, 24, "spruce_slab")


def test_good_house_passes():
    r = check_build(build(house), 16)
    assert r["pass"], r


def test_examples():
    load = lambda n: json.loads((EXAMPLES / f"{n}.json").read_text())
    assert check_build(load("cottage"), 16)["pass"]
    assert check_build(load("tower"), 32)["pass"]
    damaged = check_build(load("cottage_damaged"), 16)
    assert not damaged["pass"] and any("junk" in r for r in damaged["reasons"])
    blob = check_build(load("blob"), 16)
    assert not blob["pass"] and any("blob" in r for r in blob["reasons"])


def test_tier_over_hidden_gap_is_not_floating():
    def pagoda(g):
        g.safeFill(20, 0, 20, 30, 4, 30, "stone_bricks", {"mode": "outline"})   # lower tier, closed box
        for x in (22, 28):                                                       # upper tier, one-block gap above the roof
            g.safeFill(x, 6, 22, x, 9, 28, "oak_planks")
        for z in (22, 28):
            g.safeFill(22, 6, z, 28, 9, z, "oak_planks")
    r = check_build(build(pagoda), 32)
    assert r["metrics"]["hover_frac"] == 0 and r["pass"], r


def test_hovering_part_fails():
    def hovering(g):
        house(g)
        g.safeFill(22, 20, 22, 28, 22, 26, "stone")  # big chunk far above the roof
    r = check_build(build(hovering), 32)
    assert any("hovering" in x for x in r["reasons"])


def test_size_and_types():
    r = check_build(build(lambda g: g.safeFill(0, 0, 0, 40, 3, 3, "stone", {"mode": "outline"})), 16)
    assert any("exceeds max edge" in x for x in r["reasons"])
    assert any("block types" in x for x in r["reasons"])
