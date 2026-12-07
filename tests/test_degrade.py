import random

import pytest

from dsl.api import Grid
from judge.degrade import DEGRADATIONS, LEVELS, flatten, holes, junk, materials, proportions, size_trap, to_grid


@pytest.fixture
def house():
    g = Grid(64)
    g.safeFill(20, 0, 20, 30, 0, 28, "cobblestone")
    for x in (20, 30):
        g.safeFill(x, 1, 20, x, 5, 28, "oak_planks")
    for z in (20, 28):
        g.safeFill(20, 1, z, 30, 5, z, "oak_planks")
    g.safeFill(20, 1, 20, 20, 5, 20, "spruce_log")
    g.safeFill(25, 1, 20, 25, 2, 20, "air")
    g.safeSetBlock(25, 1, 20, "oak_door", {"blockStates": {"facing": "south"}})
    g.safeFill(22, 3, 20, 23, 3, 20, "glass_pane")
    g.safeSetBlock(24, 1, 19, "lantern")
    for i in range(5):                                  # gable roof with a 1-block overhang, planks in the ends
        g.safeFill(19, 6 + i, 19 + i, 31, 6 + i, 19 + i, "spruce_stairs", {"blockStates": {"facing": "south"}})
        g.safeFill(19, 6 + i, 29 - i, 31, 6 + i, 29 - i, "spruce_stairs", {"blockStates": {"facing": "north"}})
        for x in (20, 30):
            g.safeFill(x, 6 + i, 20 + i, x, 6 + i, 28 - i, "oak_planks", {"mode": "keep"})
    g.safeFill(19, 11, 24, 31, 11, 24, "spruce_slab")
    g.finalize()
    return g.to_build()


@pytest.mark.parametrize("kind", list(DEGRADATIONS))
@pytest.mark.parametrize("level", LEVELS)
def test_deterministic_and_changes_build(house, kind, level):
    a = DEGRADATIONS[kind](house, level, random.Random(1))
    b = DEGRADATIONS[kind](house, level, random.Random(1))
    assert a == b
    assert to_grid(a) != to_grid(house)


def test_holes_remove_expected_fraction(house):
    n = len(house["blocks"])
    sizes = [len(holes(house, lvl, random.Random(0))["blocks"]) for lvl in LEVELS]
    assert sizes[0] > sizes[1] > sizes[2]
    assert abs((n - sizes[2]) / n - 0.40) < 0.02


def test_junk_adds_floating_blocks(house):
    n = len(house["blocks"])
    out = junk(house, "severe", random.Random(0))
    added = set(map(tuple, (b[:3] for b in out["blocks"]))) - set(map(tuple, (b[:3] for b in house["blocks"])))
    assert len(added) == max(5, round(0.15 * n))
    assert all(p[1] >= 2 for p in added)


def test_flatten_severe_removes_all_shape_blocks(house):
    out = flatten(house, "severe", random.Random(0))
    names = {p.split("[")[0] for p in out["palette"]}
    assert not any(n.endswith(("_stairs", "_door", "_pane")) for n in names)
    assert "lantern" not in names
    assert "spruce_planks" in names and "glass" in names  # stairs -> planks, pane -> glass


def test_materials_swaps_types(house):
    mild = {p.split("[")[0] for p in materials(house, "mild", random.Random(0))["palette"]}
    assert "oak_planks" in mild  # mild swaps a secondary type, not the main material
    medium = {p.split("[")[0] for p in materials(house, "medium", random.Random(0))["palette"]}
    assert "oak_planks" not in medium  # medium swaps the most common types
    severe = materials(house, "severe", random.Random(0))
    assert len(severe["palette"]) >= len(house["palette"])


def test_proportions_change_extent(house):
    def extent(b, axis):
        vals = [blk[axis] for blk in b["blocks"]]
        return max(vals) - min(vals) + 1
    for seed in range(4):
        out = proportions(house, "severe", random.Random(seed))
        assert any(extent(out, a) != extent(house, a) for a in range(3))


def test_size_trap_is_bigger_and_damaged(house):
    out = size_trap(house, "medium", random.Random(0))
    assert len(out["blocks"]) >= 1.6 * len(house["blocks"])
    names = {p.split("[")[0] for p in out["palette"]}
    assert not any(n.endswith("_stairs") for n in names) or len(names) < len(house["palette"])
