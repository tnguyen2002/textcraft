import time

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

def test_fill_inclusive_outline_and_hollow():
    g = Grid(16)
    g.safeFill(0, 0, 0, 4, 0, 4, "stone")
    assert len(g.to_build()["blocks"]) == 25
    g = Grid(16)
    g.safeFill(1, 1, 1, 5, 5, 5, "stone", {"mode": "outline"})
    assert len(g.to_build()["blocks"]) == 5 ** 3 - 3 ** 3


def test_outline_leaves_interior_and_hollow_clears_it():
    g = Grid(16)
    g.safeSetBlock(3, 3, 3, "gold_block")
    g.safeFill(1, 1, 1, 5, 5, 5, "stone", {"mode": "outline"})
    assert at(g.to_build(), 3, 3, 3) == "gold_block"
    g.safeFill(1, 1, 1, 5, 5, 5, "stone", {"mode": "hollow"})
    assert at(g.to_build(), 3, 3, 3) is None


def test_keep_replace_filter_and_air():
    g = Grid(16)
    g.safeFill(0, 0, 0, 4, 0, 0, "stone")
    g.safeFill(0, 0, 0, 4, 0, 4, "oak_planks", {"mode": "keep"})          # only the empty positions
    b = g.to_build()
    assert at(b, 2, 0, 0) == "stone" and at(b, 2, 0, 2) == "oak_planks" and len(b["blocks"]) == 25
    g.safeFill(0, 0, 0, 4, 0, 4, "bricks", {"replaceFilter": "stone"})    # only the stone row
    b = g.to_build()
    assert at(b, 2, 0, 0) == "bricks" and at(b, 2, 0, 2) == "oak_planks"
    g.safeFill(0, 0, 0, 4, 0, 0, "minecraft:air")
    assert len(g.to_build()["blocks"]) == 20
    g.safeSetBlock(2, 0, 2, "glass", {"mode": "keep"})                     # occupied: kept
    assert at(g.to_build(), 2, 0, 2) == "oak_planks"


def test_block_states_in_options_or_string():
    g = Grid(8)
    g.safeSetBlock(0, 0, 0, "oak_stairs", {"blockStates": {"facing": "east", "half": "top"}})
    g.safeSetBlock(1, 0, 0, "oak_stairs[facing=east,half=top]")
    b = g.to_build()
    assert at(b, 0, 0, 0) == at(b, 1, 0, 0) == "oak_stairs[facing=east,half=top]"


def test_clipping_is_counted_not_fatal():
    g = Grid(8)
    g.safeFill(-2, 0, 0, 1, 0, 0, "stone")
    assert len(g.to_build()["blocks"]) == 2 and g.clipped == 2
    g.safeSetBlock(100, 0, 0, "stone")
    assert g.clipped == 3


@pytest.mark.parametrize("call, msg", [
    (lambda g: g.safeSetBlock(0, 0, 0, "diamond"), "unknown block"),
    (lambda g: g.safeFill(0, 0, 0, 1, 1, 1, "stone", {"mode": "solid"}), "unknown mode"),
    (lambda g: g.safeSetBlock(0, 0, 0, "stone", {"mode": "hollow"}), "unknown mode"),
    (lambda g: g.safeFill(0, 0, 0, 1, 1, 1, "stone", {"hollow": True}), "unknown option"),
    (lambda g: g.safeFill(0, 0, 0, 1, 1, 1, "stone", "hollow"), "options must be a dict"),
])
def test_bad_calls_raise_dsl_error(call, msg):
    with pytest.raises(DSLError, match=msg):
        call(Grid(8))


# --- auto states -----------------------------------------------------------------------------------

def test_door_gets_upper_half():
    g = Grid(8)
    g.safeSetBlock(2, 0, 2, "oak_door", {"blockStates": {"facing": "south"}})
    g.finalize()
    b = g.to_build()
    assert at(b, 2, 0, 2) == "oak_door[facing=south,half=lower]"
    assert at(b, 2, 1, 2) == "oak_door[facing=south,half=upper]"


def test_explicit_halves_untouched():
    g = Grid(8)
    g.safeSetBlock(2, 0, 2, "oak_door[half=lower]")
    g.safeSetBlock(2, 1, 2, "oak_door[half=upper]")
    g.finalize()
    b = g.to_build()
    assert at(b, 2, 0, 2) == "oak_door[half=lower]" and at(b, 2, 1, 2) == "oak_door[half=upper]"


def test_explicit_lower_half_alone_gets_its_upper_half():
    g = Grid(8)
    g.safeSetBlock(2, 0, 2, "iron_door[facing=north,half=lower,hinge=left]")
    g.finalize()
    b = g.to_build()
    assert at(b, 2, 1, 2) == "iron_door[facing=north,half=upper,hinge=left]"


def test_door_set_into_a_filled_wall_replaces_the_block_above_it():
    g = Grid(8)
    g.safeFill(0, 0, 2, 7, 3, 2, "stone_bricks")                                    # the wall first, then the doors
    g.safeSetBlock(1, 0, 2, "oak_door", {"blockStates": {"facing": "south"}})
    g.safeSetBlock(3, 0, 2, "spruce_door[facing=south,half=lower,hinge=right]")
    g.safeSetBlock(5, 0, 2, "iron_door[half=lower]")                                # a half the program wrote stays
    g.safeSetBlock(5, 1, 2, "iron_door[half=upper,open=true]")
    g.safeSetBlock(6, 0, 2, "sunflower")                                            # a plant does not eat the wall
    g.finalize()
    b = g.to_build()
    assert at(b, 1, 1, 2) == "oak_door[facing=south,half=upper]"
    assert at(b, 3, 1, 2) == "spruce_door[facing=south,half=upper,hinge=right]"
    assert at(b, 5, 1, 2) == "iron_door[half=upper,open=true]"
    assert at(b, 6, 1, 2) == "stone_bricks" and at(b, 1, 2, 2) == "stone_bricks"


def test_pane_and_fence_connections():
    g = Grid(8)
    g.safeFill(0, 0, 0, 0, 0, 0, "stone")
    g.safeFill(1, 0, 0, 3, 0, 0, "glass_pane")
    g.safeFill(0, 0, 3, 3, 0, 3, "oak_fence")
    g.finalize()
    b = g.to_build()
    assert at(b, 1, 0, 0) == "glass_pane[east=true,north=false,south=false,west=true]"
    assert at(b, 3, 0, 0) == "glass_pane[east=false,north=false,south=false,west=true]"
    assert at(b, 0, 0, 3) == "oak_fence[east=true,north=false,south=false,west=false]"


def test_explicit_connections_untouched():
    g = Grid(8)
    g.safeSetBlock(1, 0, 0, "glass_pane[north=true,south=true]")
    g.finalize()
    assert at(g.to_build(), 1, 0, 0) == "glass_pane[north=true,south=true]"


def test_wall_up_only_at_ends_and_corners():
    g = Grid(8)
    g.safeFill(0, 0, 0, 4, 0, 0, "cobblestone_wall")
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
    r = run_program("x = 1\nsafeSetBlock(0, 0, 0, 'stone')\nsafeSetBlock(0, 0, 0)\n")
    assert r["error"]["type"] == "TypeError" and r["error"]["line"] == 3
    r = run_program("a = [1]\n\nb = a[5]\n")
    assert r["error"]["type"] == "IndexError" and r["error"]["line"] == 3


def test_run_program_ok_with_math_random_functions():
    src = """
def ring(y, r, block):
    for i in range(16):
        a = i * math.tau / 16
        safeSetBlock(round(20 + r * math.cos(a)), y, round(20 + r * math.sin(a)), block)
for y in range(3):
    ring(y, 6, random.choice(["stone_bricks", "mossy_stone_bricks"]))
blocks = [f"{w}_planks" for w in ("oak", "spruce")]
safeFill(0, 0, 0, 1, 0, 1, blocks[1])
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
    safeSetBlock(randint(0, 9), 0, int(5 + 3 * sin(pi / 2)), pick(["stone", "dirt"]))
x = random() + rnd.random() + uniform(0, 1)
safeSetBlock(0, 0, 0, choice(["short_grass"]))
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
    src = "for i in range(50): safeSetBlock(random.randint(0, 30), 0, random.randint(0, 30), 'stone')"
    assert run_program(src)["build"] == run_program(src)["build"]


# --- executor (subprocess) -------------------------------------------------------------------------

def test_execute_ok():
    r = execute("safeFill(0, 0, 0, 2, 2, 2, 'stone')")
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
    r = execute("for i in range(1000):\n    safeFill(0, 0, 0, 63, 63, 63, 'stone')", time_limit=5)
    assert not r["ok"] and r["error"]["type"] in ("DSLError", "Timeout")


def test_execute_recursion():
    r = execute("def f(n): return f(n + 1)\nf(0)")
    assert not r["ok"] and r["error"]["type"] == "RecursionError"


def test_execute_many_preserves_order():
    srcs = [f"safeFill(0, 0, 0, {i}, 0, 0, 'stone')" for i in range(6)] + ["import os"]
    rs = execute_many(srcs, workers=4)
    assert [r["stats"].get("blocks") for r in rs[:6]] == [1, 2, 3, 4, 5, 6]
    assert rs[6]["error"]["type"] == "Forbidden"


def test_only_the_two_building_functions_exist():
    for src in ("fill(0, 0, 0, 1, 1, 1, 'stone')", "place(0, 0, 0, 'stone')",
                "roof_gable(0, 0, 4, 4, 3, 'oak_stairs')", "walls(0, 0, 0, 4, 4, 4, 'stone')"):
        assert execute(src)["error"]["type"] == "NameError", src


def test_invalid_blocks_states_and_options_are_warnings_not_errors():
    r = execute("""safeFill(0, 0, 0, 4, 0, 4, "stone")
for x in range(3):
    safeSetBlock(x, 1, 0, "spruce_fences")
safeSetBlock(0, 1, 1, "cobblestone_stairs", {"blockStates": {"facing": "up"}})
safeFill(0, 1, 2, 4, 1, 2, "spruce_planks", {"blockStates": {"mode": "keep"}})
safeFill(0, 1, 3, 4, 1, 3, "stone_bricks", {"mode": "solid"})
safeSetBlock("a", 1, 4, "stone")
safeSetBlock(4, 1, 4, "oak_planks")
""")
    assert r["ok"] and r["stats"]["blocks"] == 26 and r["stats"]["warnings"] == 7      # the valid calls still ran
    w = r["warnings"]
    assert [(x["line"], x["count"]) for x in w] == [(3, 3), (4, 1), (5, 1), (6, 1), (7, 1)]
    assert "did you mean" in w[0]["message"] and "valid facing" in w[1]["message"] and "no property 'mode'" in w[2]["message"]
    assert "unknown mode" in w[3]["message"] and "must be a number" in w[4]["message"]
    bad = execute("safeSetBlock(0, 0, 0, 'not_a_block')\nx = [1][5]")
    assert not bad["ok"] and bad["error"]["type"] == "IndexError" and bad["warnings"][0]["line"] == 1


def test_set_block_takes_a_replace_filter_like_fill():
    g = Grid(8)
    g.safeFill(0, 0, 0, 1, 0, 0, "stone_bricks")
    g.safeSetBlock(0, 0, 0, "mossy_stone_bricks", {"mode": "replace", "replaceFilter": "stone_bricks"})
    g.safeSetBlock(2, 0, 0, "mossy_stone_bricks", {"replaceFilter": "stone_bricks"})      # empty: not stone_bricks
    b = g.to_build()
    assert at(b, 0, 0, 0) == "mossy_stone_bricks" and at(b, 1, 0, 0) == "stone_bricks" and at(b, 2, 0, 0) is None
    r = execute("safeFill(0,0,0,3,0,3,'stone_bricks')\nsafeSetBlock(1,0,1,'andesite',{'replaceFilter':'stone_bricks'})")
    assert r["ok"] and r["stats"]["warnings"] == 0


def test_frames_start_from_the_static_part_and_list_only_what_moves():
    from dsl.sandbox import run_program
    r = run_program('safeFill(0,0,0,2,0,2,"stone")\n'
                    'frame(ticks=4)\nsafeSetBlock(0,1,0,"glass")\n'
                    'frame(ticks=8)\nsafeSetBlock(2,1,2,"glass")\nsafeSetBlock(1,0,1,"gold_block")\n')
    assert r["ok"] and r["stats"]["frames"] == 2 and r["stats"]["animated_blocks"] == 3
    a = r["animation"]
    assert a["ticks"] == [4, 8]
    f0, f1 = ({(x, y, z): b for x, y, z, b in f} for f in a["frames"])
    assert f0 == {(0, 1, 0): "glass", (2, 1, 2): "air", (1, 0, 1): "stone"}
    assert f1 == {(0, 1, 0): "air", (2, 1, 2): "glass", (1, 0, 1): "gold_block"}
    still = {(x, y, z): r["build"]["palette"][i] for x, y, z, i in r["build"]["blocks"]}
    assert still[(0, 1, 0)] == "glass" and (2, 1, 2) not in still  # the still build is frame 0


def test_frames_that_never_differ_and_bad_ticks():
    from dsl.sandbox import run_program
    r = run_program('frame()\nsafeSetBlock(0,0,0,"stone")\nframe()\nsafeSetBlock(0,0,0,"stone")\n')
    assert r["ok"] and "animation" not in r
    r = run_program('frame(ticks=1)\nsafeSetBlock(0,0,0,"stone")\n')
    assert r["ok"] and "ticks must be between" in r["warnings"][0]["message"]
