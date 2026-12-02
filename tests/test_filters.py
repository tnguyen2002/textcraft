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
    g.fill(20, 0, 20, 30, 0, 28, "cobblestone")
    g.walls(20, 1, 20, 30, 5, 28, "oak_planks")
    g.roof_gable(20, 20, 30, 28, 6, "spruce_stairs", overhang=1, gable="oak_planks")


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
        g.fill(20, 0, 20, 30, 4, 30, "stone_bricks", hollow=True)   # lower tier, closed box
        g.walls(22, 6, 22, 28, 9, 28, "oak_planks")                # upper tier, one-block gap above the roof
    r = check_build(build(pagoda), 32)
    assert r["metrics"]["hover_frac"] == 0 and r["pass"], r


def test_hovering_part_fails():
    def hovering(g):
        house(g)
        g.fill(22, 20, 22, 28, 22, 26, "stone")  # big chunk far above the roof
    r = check_build(build(hovering), 32)
    assert any("hovering" in x for x in r["reasons"])


def test_size_and_types():
    r = check_build(build(lambda g: g.fill(0, 0, 0, 40, 3, 3, "stone", hollow=True)), 16)
    assert any("exceeds max edge" in x for x in r["reasons"])
    assert any("block types" in x for x in r["reasons"])
