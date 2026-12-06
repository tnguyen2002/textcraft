"""MC-Bench-style API: two building functions, safeSetBlock and safeFill, on the textcraft voxel grid.

They mirror the helpers in mc-bench/orchestrator's mineflayer.py, which wrap the vanilla /setblock and /fill
commands (same names, argument order and modes). Here they write into dsl.api.Grid instead of a live server,
so the grid, block table, sandbox and automatic block states (fence/pane connections, door upper halves) are
the same as for the textcraft DSL; only the functions a program may call differ. Run a program with them
through `dsl.execute(source, api="mcbench")`.

SPEC is the model-facing reference: dsl/spec.md with its Functions and Example sections replaced.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .api import DSLError, Grid

SET_MODES = ("replace", "destroy", "keep")
FILL_MODES = ("replace", "destroy", "keep", "outline", "hollow")


def _options(options, modes: tuple[str, ...], allowed: tuple[str, ...]) -> tuple[dict, str, object]:
    if options is None:
        return {}, "replace", None
    if not isinstance(options, dict):
        raise DSLError('options must be a dict such as {"blockStates": {"facing": "south"}, "mode": "keep"}')
    unknown = [k for k in options if k not in allowed]
    if unknown:
        raise DSLError(f"unknown option {unknown[0]!r} (valid: {', '.join(allowed)})")
    states = options.get("blockStates") or {}
    if not isinstance(states, dict):
        raise DSLError('blockStates must be a dict such as {"facing": "south"}')
    mode = options.get("mode") or "replace"
    if mode not in modes:
        raise DSLError(f"unknown mode {mode!r} (valid: {', '.join(modes)})")
    return states, mode, options.get("replaceFilter")


def _name(block):
    return block.removeprefix("minecraft:") if isinstance(block, str) else block


def bind(grid: Grid) -> dict:
    """The names an MC-Bench-style program can call, bound to `grid`."""

    def safeSetBlock(x, y, z, blockType, options=None) -> None:
        safeFill(x, y, z, x, y, z, blockType, options, _modes=SET_MODES, _allowed=("blockStates", "mode"))

    def safeFill(x1, y1, z1, x2, y2, z2, blockType, options=None, *, _modes=FILL_MODES,
                 _allowed=("blockStates", "mode", "replaceFilter")) -> None:
        states, mode, only = _options(options, _modes, _allowed)
        val = grid._block(_name(blockType), **states)
        lo, hi = grid._box(x1, y1, z1, x2, y2, z2)
        vol = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)
        grid._count(vol)
        clo, chi = [max(0, v) for v in lo], [min(grid.size - 1, v) for v in hi]
        if any(a > b for a, b in zip(clo, chi)):
            grid.clipped += vol
            return
        grid.clipped += vol - (chi[0] - clo[0] + 1) * (chi[1] - clo[1] + 1) * (chi[2] - clo[2] + 1)
        view = grid.idx[clo[0]:chi[0] + 1, clo[1]:chi[1] + 1, clo[2]:chi[2] + 1]
        if mode in ("outline", "hollow"):
            ax = [np.arange(clo[k], chi[k] + 1) for k in range(3)]
            face = [(ax[k] == lo[k]) | (ax[k] == hi[k]) for k in range(3)]
            shell = face[0][:, None, None] | face[1][None, :, None] | face[2][None, None, :]
            if mode == "hollow":
                view[~shell] = 0
            view[shell] = val
        elif mode == "keep":
            view[view == 0] = val
        elif only is not None:  # replace only blocks of one type (any state unless the filter names states)
            want = grid._block(_name(only))
            name = None if want == 0 else grid.palette[want]
            ids = [i for i, b in enumerate(grid.palette)
                   if (b is None and name is None) or (b is not None and name is not None
                                                       and (b == name or b.split("[")[0] == name))]
            view[np.isin(view, ids)] = val
        else:  # replace / destroy
            view[...] = val

    return {"safeSetBlock": safeSetBlock, "safeFill": safeFill}


FUNCTIONS = '''## Functions
There are exactly two building functions (they work like the /setblock and /fill commands):
```python
safeSetBlock(x, y, z, blockType, options=None)
    # one block. options is a dict: {"blockStates": {"facing": "south"}, "mode": "replace"}
    # mode: "replace" (default), "destroy" (same result here), "keep" (only if the position is empty)
safeFill(x1, y1, z1, x2, y2, z2, blockType, options=None)
    # a box with inclusive corners. options: {"blockStates": {...}, "mode": ..., "replaceFilter": "stone"}
    # mode: "replace" (default; with replaceFilter, only blocks of that type are replaced), "destroy",
    #       "keep" (only empty positions), "outline" (only the 6 faces; interior untouched),
    #       "hollow" (the 6 faces, and the interior becomes air)
```
Block states go either in the block string (`"oak_stairs[facing=east]"`) or in `options["blockStates"]`.
There are no helpers for walls, lines, circles, spheres, domes or roofs: build them yourself with loops and `def`.
'''

EXAMPLE = '''## Example
```python
# small spruce cabin, 9x7 footprint, centered in the grid
x0, z0 = 27, 28
x1, z1 = x0 + 8, z0 + 6
safeFill(x0, 0, z0, x1, 0, z1, "cobblestone")                      # foundation
for x in (x0, x1):                                                  # four walls
    safeFill(x, 1, z0, x, 4, z1, "spruce_planks")
for z in (z0, z1):
    safeFill(x0, 1, z, x1, 4, z, "spruce_planks")
for x, z in [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]:               # log corner posts
    safeFill(x, 1, z, x, 4, z, "stripped_spruce_log", {"blockStates": {"axis": "y"}})
safeSetBlock(x0 + 4, 1, z0, "spruce_door", {"blockStates": {"facing": "south"}})
for x in (x0 + 2, x1 - 2):
    safeFill(x, 2, z0, x, 3, z0, "glass_pane")
for i in range(4):                                                  # gable roof, ridge along x, 1 block overhang
    y = 5 + i
    safeFill(x0 - 1, y, z0 - 1 + i, x1 + 1, y, z0 - 1 + i, "dark_oak_stairs", {"blockStates": {"facing": "south"}})
    safeFill(x0 - 1, y, z1 + 1 - i, x1 + 1, y, z1 + 1 - i, "dark_oak_stairs", {"blockStates": {"facing": "north"}})
    for x in (x0, x1):                                              # triangular end walls under the roof
        safeFill(x, y, z0 + i, x, y, z1 - i, "spruce_planks", {"mode": "keep"})
safeFill(x0 - 1, 9, z0 + 3, x1 + 1, 9, z0 + 3, "dark_oak_slab")    # ridge
safeFill(x1 - 1, 1, z1 - 1, x1 - 1, 9, z1 - 1, "bricks")           # chimney
safeSetBlock(x0 + 3, 1, z0 - 1, "lantern")
```
'''


def _spec() -> str:
    """dsl/spec.md with the Functions and Example sections swapped for the two-function versions."""
    spec = (Path(__file__).resolve().parent / "spec.md").read_text()
    head, rest = spec.split("## Functions", 1)
    also = rest[rest.index("Also available:"):rest.index("## Example")]
    head = head.replace("`fill(0,0,0, 4,0,4, ...)`", '`safeFill(0,0,0, 4,0,4, "stone")`')
    return head + FUNCTIONS + also + EXAMPLE


SPEC = _spec()
