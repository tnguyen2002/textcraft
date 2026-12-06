import time

import numpy as np
import pytest

from dsl import blocks as B
from dsl import execute, execute_many
from dsl.api import DSLError, Grid
from dsl.sandbox import ProgramError, check_ast, run_program


def at(build, x, y, z):
    for bx, by, bz, i in build["blocks"]:
        if (bx, by, bz) == (x, y, z):
            return build["palette"][i]
    return None


# --- blocks -----------------------------------------------------------------------------------------

def test_canonical_sorts_and_merges_props():
    assert B.canonical("minecraft:oak_stairs[half=top,facing=east]") == "oak_stairs[facing=east,half=top]"
    assert B.canonical("oak_door", facing="south", open=False) == "oak_door[facing=south,open=false]"
    assert B.canonical("stone_bricks") == "stone_bricks"
    assert B.canonical("air") is None


@pytest.mark.parametrize("bad, msg", [
    ("stone_brick", "did you mean"),
    ("oak_stairs[facing=up]", "valid facing"),
    ("stone_bricks[axis=y]", "no property"),
    ("barrier", "unknown block"),
    ("oak stairs[[", "bad block string"),
])
def test_canonical_rejects(bad, msg):
    with pytest.raises(B.BlockError, match=msg):
        B.canonical(bad)


def test_shape_heuristics():
    assert B.is_full_cube("stone_bricks") and B.is_full_cube("oak_planks") and B.is_full_cube("glass")
    assert B.is_full_cube("grass_block") and B.is_full_cube("bedrock")
    assert not B.is_full_cube("oak_stairs") and not B.is_full_cube("torch") and not B.is_full_cube("grass")
    assert B.connect_kind("glass_pane") == "pane" and B.connect_kind("red_stained_glass_pane") == "pane"
    assert B.connect_kind("oak_fence") == "fence" and B.connect_kind("oak_fence_gate") is None
    assert B.connect_kind("cobblestone_wall") == "wall" and B.connect_kind("oak_wall_sign") is None
    assert B.is_two_tall("oak_door") and B.is_two_tall("sunflower") and not B.is_two_tall("oak_stairs")


# --- grid primitives -------------------------------------------------------------------------------

def test_fill_inclusive_and_hollow():
    g = Grid(16)
    g.fill(0, 0, 0, 4, 0, 4, "stone")
    assert len(g.to_build()["blocks"]) == 25
    g = Grid(16)
    g.fill(1, 1, 1, 5, 5, 5, "stone", hollow=True)
    assert len(g.to_build()["blocks"]) == 5 ** 3 - 3 ** 3


def test_hollow_leaves_interior_untouched():
    g = Grid(16)
    g.place(3, 3, 3, "gold_block")
    g.fill(1, 1, 1, 5, 5, 5, "stone", hollow=True)
    assert at(g.to_build(), 3, 3, 3) == "gold_block"


def test_walls_and_clear():
    g = Grid(16)
    g.walls(0, 0, 0, 4, 2, 4, "stone")
    assert len(g.to_build()["blocks"]) == 3 * 16  # 16-block ring, 3 high
    g.clear(0, 0, 0, 4, 2, 0)
    assert len(g.to_build()["blocks"]) == 3 * 11


def test_clipping_is_counted_not_fatal():
    g = Grid(8)
    g.fill(-2, 0, 0, 1, 0, 0, "stone")
    assert len(g.to_build()["blocks"]) == 2 and g.clipped == 2
    g.place(100, 0, 0, "stone")
    assert g.clipped == 3


def test_line_endpoints_and_length():
    g = Grid(16)
    g.line(0, 0, 0, 9, 3, 0, "stone")
    b = g.to_build()
    assert len(b["blocks"]) == 10 and at(b, 0, 0, 0) and at(b, 9, 3, 0)


def test_cylinder_hollow_ring_and_axis():
    g = Grid(32)
    g.cylinder(10, 0, 10, 4, 3, "stone", hollow=True)
    pts = np.array(g.to_build()["blocks"])[:, :3]
    assert set(pts[:, 1]) == {0, 1, 2}
    assert at(g.to_build(), 10, 0, 10) is None  # center empty
    g = Grid(32)
    g.cylinder(5, 10, 10, 2, 6, "stone", axis="x")
    pts = np.array(g.to_build()["blocks"])[:, :3]
    assert pts[:, 0].min() == 5 and pts[:, 0].max() == 10


def test_dome_is_upper_half():
    g = Grid(32)
    g.dome(16, 0, 16, 5, "stone")
    ys = np.array(g.to_build()["blocks"])[:, 1]
    assert ys.min() == 0 and ys.max() == 5


def test_roof_gable_stairs_ridge_and_gable():
    g = Grid(32)
    g.roof_gable(0, 0, 6, 4, 5, "oak_stairs", axis="x", gable="oak_planks")
    b = g.to_build()
    assert at(b, 3, 5, 0) == "oak_stairs[facing=south,half=bottom]"  # low-z slope ascends toward +z
    assert at(b, 3, 5, 4) == "oak_stairs[facing=north,half=bottom]"
    assert at(b, 3, 7, 2) == "oak_slab[type=bottom]"  # ridge row of a 5-wide roof
    assert at(b, 0, 5, 2) == "oak_planks" and at(b, 6, 6, 2) == "oak_planks"  # gable end walls
    assert at(b, 3, 5, 2) is None  # nothing under the roof in the middle


def test_roof_gable_axis_z_and_overhang():
    g = Grid(32)
    g.roof_gable(5, 5, 9, 9, 0, "stone_brick_stairs", axis="z", overhang=1)
    b = g.to_build()
    assert at(b, 4, 0, 4) == "stone_brick_stairs[facing=east,half=bottom]"
    assert at(b, 10, 0, 10) == "stone_brick_stairs[facing=west,half=bottom]"


def test_bad_block_raises_dsl_error():
    with pytest.raises(DSLError, match="unknown block"):
        Grid(8).place(0, 0, 0, "diamond")


# --- auto states -----------------------------------------------------------------------------------

def test_door_gets_upper_half():
    g = Grid(8)
    g.place(2, 0, 2, "oak_door", facing="south")
    g.finalize()
    b = g.to_build()
    assert at(b, 2, 0, 2) == "oak_door[facing=south,half=lower]"
    assert at(b, 2, 1, 2) == "oak_door[facing=south,half=upper]"


def test_explicit_halves_untouched():
    g = Grid(8)
    g.place(2, 0, 2, "oak_door[half=lower]")
    g.place(2, 1, 2, "oak_door[half=upper]")
    g.finalize()
    b = g.to_build()
    assert at(b, 2, 0, 2) == "oak_door[half=lower]" and at(b, 2, 1, 2) == "oak_door[half=upper]"


def test_pane_and_fence_connections():
    g = Grid(8)
    g.fill(0, 0, 0, 0, 0, 0, "stone")
    g.fill(1, 0, 0, 3, 0, 0, "glass_pane")
    g.fill(0, 0, 3, 3, 0, 3, "oak_fence")
    g.finalize()
    b = g.to_build()
    assert at(b, 1, 0, 0) == "glass_pane[east=true,north=false,south=false,west=true]"
    assert at(b, 3, 0, 0) == "glass_pane[east=false,north=false,south=false,west=true]"
    assert at(b, 0, 0, 3) == "oak_fence[east=true,north=false,south=false,west=false]"


def test_explicit_connections_untouched():
    g = Grid(8)
    g.place(1, 0, 0, "glass_pane[north=true,south=true]")
    g.finalize()
    assert at(g.to_build(), 1, 0, 0) == "glass_pane[north=true,south=true]"


def test_wall_up_only_at_ends_and_corners():
    g = Grid(8)
    g.fill(0, 0, 0, 4, 0, 0, "cobblestone_wall")
    g.finalize()
    b = g.to_build()
    assert "up=false" in at(b, 2, 0, 0) and "east=low" in at(b, 2, 0, 0)
    assert "up=true" in at(b, 0, 0, 0)


# --- sandbox ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("src, kind", [
    ("import os", "Forbidden"),
    ("from os import path", "Forbidden"),
    ("x = ().__class__", "Forbidden"),
    ("__import__('os')", "Forbidden"),
    ("'{0.__class__}'.format(1)", "Forbidden"),
    ("class A: pass", "Forbidden"),
    ("try:\n  pass\nexcept Exception:\n  pass", "Forbidden"),
    ("def f(): yield 1", "Forbidden"),
    ("x = (", "SyntaxError"),
])
def test_ast_rejects(src, kind):
    with pytest.raises(ProgramError) as e:
        check_ast(src)
    assert e.value.kind == kind


def test_unavailable_builtins():
    for src in ("open('x')", "eval('1')", "exec('1')", "getattr(1, 'real')", "type(1)", "globals()"):
        r = run_program(src)
        assert not r["ok"] and r["error"]["type"] == "NameError", src


def test_error_line_numbers():
    r = run_program("x = 1\nplace(0, 0, 0, 'stone')\nplace(0, 0, 0, 'not_a_block')\n")
    assert r["error"]["type"] == "DSLError" and r["error"]["line"] == 3
    assert r["error"]["message"].startswith("unknown block 'not_a_block'")
    r = run_program("a = [1]\n\nb = a[5]\n")
    assert r["error"]["type"] == "IndexError" and r["error"]["line"] == 3


def test_run_program_ok_with_math_random_functions():
    src = """
def ring(y, r, block):
    for i in range(16):
        a = i * math.tau / 16
        place(round(20 + r * math.cos(a)), y, round(20 + r * math.sin(a)), block)
for y in range(3):
    ring(y, 6, random.choice(["stone_bricks", "mossy_stone_bricks"]))
blocks = [f"{w}_planks" for w in ("oak", "spruce")]
fill(0, 0, 0, 1, 0, 1, blocks[1])
"""
    r = run_program(src)
    assert r["ok"], r["error"]
    assert r["stats"]["blocks"] > 40 and r["stats"]["bbox"]["size"][1] == 3


def test_allowed_imports_and_random_conveniences():
    src = """
import math
import random as rnd
from random import choice as pick
from math import sin, pi
for _ in range(3):
    place(randint(0, 9), 0, int(5 + 3 * sin(pi / 2)), pick(["stone", "dirt"]))
x = random() + rnd.random() + uniform(0, 1)
place(0, 0, 0, choice(["short_grass"]))
"""
    r = run_program(src)
    assert r["ok"], r["error"]
    assert "grass" in r["build"]["palette"]


@pytest.mark.parametrize("src", ["import os", "from os import path", "from math import *",
                                 "import random.os", "from . import x"])
def test_other_imports_rejected(src):
    r = run_program(src)
    assert not r["ok"] and r["error"]["type"] in ("Forbidden", "SyntaxError")


def test_random_is_deterministic():
    src = "for i in range(50): place(random.randint(0, 30), 0, random.randint(0, 30), 'stone')"
    assert run_program(src)["build"] == run_program(src)["build"]


# --- executor (subprocess) -------------------------------------------------------------------------

def test_execute_ok():
    r = execute("fill(0, 0, 0, 2, 2, 2, 'stone')")
    assert r["ok"] and r["stats"]["blocks"] == 27
    assert r["build"]["palette"] == ["stone"]


def test_execute_timeout():
    t = time.time()
    r = execute("while True:\n    pass", time_limit=0.5)
    assert not r["ok"] and r["error"]["type"] == "Timeout"
    assert time.time() - t < 5


def test_execute_timeout_cannot_be_swallowed():
    r = execute("def f():\n  while True: pass\nf()", time_limit=0.5)
    assert r["error"]["type"] == "Timeout"


def test_execute_write_cap():
    r = execute("for i in range(1000):\n    fill(0, 0, 0, 63, 63, 63, 'stone')", time_limit=5)
    assert not r["ok"] and r["error"]["type"] in ("DSLError", "Timeout")


def test_execute_recursion():
    r = execute("def f(n): return f(n + 1)\nf(0)")
    assert not r["ok"] and r["error"]["type"] == "RecursionError"


def test_execute_many_preserves_order():
    srcs = [f"fill(0, 0, 0, {i}, 0, 0, 'stone')" for i in range(6)] + ["import os"]
    rs = execute_many(srcs, workers=4)
    assert [r["stats"].get("blocks") for r in rs[:6]] == [1, 2, 3, 4, 5, 6]
    assert rs[6]["error"]["type"] == "Forbidden"


def test_mcbench_api_has_only_setblock_and_fill():
    r = execute("""
safeFill(0, 0, 0, 4, 4, 4, "stone")
safeFill(0, 0, 0, 4, 4, 4, "glass", {"mode": "hollow"})                      # shell of glass, inside cleared
safeFill(1, 1, 1, 3, 1, 3, "oak_planks", {"mode": "keep"})                   # fills the cleared layer
safeFill(0, 0, 0, 4, 4, 4, "bricks", {"mode": "replace", "replaceFilter": "oak_planks"})
safeFill(0, 0, 0, 4, 0, 4, "minecraft:cobblestone", {"mode": "outline"})     # edge ring of the bottom face
safeSetBlock(2, 1, 2, "oak_stairs", {"blockStates": {"facing": "east"}, "mode": "keep"})   # occupied: kept
safeSetBlock(2, 2, 2, "oak_stairs", {"blockStates": {"facing": "east"}})
""", api="mcbench")
    assert r["ok"], r["error"]
    at = {(x, y, z): r["build"]["palette"][i] for x, y, z, i in r["build"]["blocks"]}
    assert at[(2, 1, 2)] == "bricks" and at[(2, 2, 2)] == "oak_stairs[facing=east]" and (2, 3, 2) not in at
    assert at[(0, 0, 0)] == "cobblestone" and at[(2, 0, 2)] == "cobblestone" and at[(4, 4, 4)] == "glass"
    assert len(at) == 125 - 27 + 9 + 1
    for src in ("fill(0, 0, 0, 1, 1, 1, 'stone')", "roof_gable(0, 0, 4, 4, 3, 'oak_stairs')"):
        assert execute(src, api="mcbench")["error"]["type"] == "NameError"
    assert execute("safeFill(0, 0, 0, 1, 1, 1, 'stone')")["error"]["type"] == "NameError"   # not in the DSL
    assert execute("safeFill(0,0,0,1,1,1,'stone',{'mode':'solid'})", api="mcbench")["error"]["type"] == "DSLError"
