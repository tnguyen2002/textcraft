"""Hand-made test builds for the renderer, written in the block-grid JSON format.

Build JSON format (shared by the executor, renderer and exporters):
    {
      "palette": ["stone_bricks", "oak_stairs[facing=east,half=bottom]", ...],  # block-state strings
      "blocks":  [[x, y, z, palette_index], ...]                                # y=0 is the first layer above ground
    }

Writes two known-winner pairs to render/examples/:
    cottage.json      vs cottage_damaged.json  (holes, floating junk, flattened detail)
    tower.json        vs blob.json             (structured build vs random solid lump)

Usage: python render/test_builds.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

OUT = Path(__file__).parent / "examples"


class Build:
    def __init__(self) -> None:
        self.grid: dict[tuple[int, int, int], str] = {}

    def place(self, x: int, y: int, z: int, block: str) -> None:
        self.grid[(x, y, z)] = block

    def fill(self, x1, y1, z1, x2, y2, z2, block, hollow=False) -> None:
        for x in range(min(x1, x2), max(x1, x2) + 1):
            for y in range(min(y1, y2), max(y1, y2) + 1):
                for z in range(min(z1, z2), max(z1, z2) + 1):
                    edge = x in (x1, x2) or y in (y1, y2) or z in (z1, z2)
                    if not hollow or edge:
                        self.place(x, y, z, block)

    def clear(self, x, y, z) -> None:
        self.grid.pop((x, y, z), None)

    def to_json(self) -> dict:
        palette: list[str] = []
        index: dict[str, int] = {}
        blocks = []
        for (x, y, z), b in sorted(self.grid.items()):
            if b == "air":
                continue
            if b not in index:
                index[b] = len(palette)
                palette.append(b)
            blocks.append([x, y, z, index[b]])
        return {"palette": palette, "blocks": blocks}


def cottage() -> Build:
    b = Build()
    W, D, H = 11, 9, 5  # footprint x: 0..W-1, z: 0..D-1, wall height
    b.fill(0, 0, 0, W - 1, 0, D - 1, "stone_bricks")  # foundation
    b.fill(0, 1, 0, W - 1, H, D - 1, "oak_planks", hollow=True)
    b.fill(1, 1, 1, W - 2, H, D - 2, "air")  # hollow interior
    for x, z in [(0, 0), (W - 1, 0), (0, D - 1), (W - 1, D - 1)]:
        b.fill(x, 1, z, x, H, z, "spruce_log[axis=y]")  # log corners
    b.fill(0, H, 0, W - 1, H, D - 1, "spruce_log[axis=x]", hollow=True)  # top beam
    b.fill(1, H, 1, W - 2, H, D - 2, "air")
    # door + windows on the front (z=0)
    b.place(5, 1, 0, "spruce_door[facing=south,half=lower,hinge=left]")
    b.place(5, 2, 0, "spruce_door[facing=south,half=upper,hinge=left]")
    for x in (2, 3, 7, 8):
        b.place(x, 2, 0, "glass_pane[east=true,west=true]")
        b.place(x, 3, 0, "glass_pane[east=true,west=true]")
    for z in (3, 5):
        for x in (0, W - 1):
            b.place(x, 2, z, "glass_pane[north=true,south=true]")
            b.place(x, 3, z, "glass_pane[north=true,south=true]")
    # gable roof along x, sloping toward front/back
    for i in range(D // 2 + 1):
        y = H + 1 + i
        for x in range(-1, W + 1):
            b.place(x, y, i - 1, "dark_oak_stairs[facing=south,half=bottom]")
            b.place(x, y, D - i, "dark_oak_stairs[facing=north,half=bottom]")
        if i - 1 < D - i - 1:
            for x in (0, W - 1):  # gable end walls
                b.fill(x, y, i, x, y, D - i - 1, "oak_planks")
    b.fill(-1, H + 1 + D // 2, D // 2, W, H + 1 + D // 2, D // 2, "dark_oak_slab[type=bottom]")
    # chimney
    b.fill(8, 1, D - 1, 8, H + 7, D - 1, "cobblestone")
    b.place(8, H + 8, D - 1, "campfire[lit=true]")
    # porch details
    b.place(4, 1, -1, "lantern[hanging=false]")
    b.place(6, 1, -1, "flower_pot")
    b.place(3, 0, -1, "oak_leaves[persistent=true]")
    b.place(7, 0, -1, "oak_leaves[persistent=true]")
    return b


def damaged(src: Build, seed: int = 0) -> Build:
    rng = random.Random(seed)
    b = Build()
    for pos, blk in src.grid.items():
        # flatten detail: stairs/slabs/panes/logs -> full plain blocks
        if "stairs" in blk or "slab" in blk:
            blk = "oak_planks"
        elif "pane" in blk:
            blk = "oak_planks"
        elif "log" in blk:
            blk = "oak_planks"
        b.grid[pos] = blk
    # knock a hole in the roof and a wall
    for (x, y, z) in list(b.grid):
        if 2 <= x <= 6 and y >= 7 and z <= 4:
            b.clear(x, y, z)
        if 7 <= x <= 10 and 1 <= y <= 3 and z == 0:
            b.clear(x, y, z)
    # floating junk
    for _ in range(40):
        b.place(rng.randint(-3, 13), rng.randint(6, 16), rng.randint(-3, 11), rng.choice(["dirt", "cobblestone", "gravel"]))
    return b


def tower() -> Build:
    b = Build()
    cx = cz = 7
    r, h = 5, 22
    for y in range(h):
        for x in range(cx - r - 1, cx + r + 2):
            for z in range(cz - r - 1, cz + r + 2):
                d = math.hypot(x - cx, z - cz)
                if r - 0.5 <= d < r + 0.5:
                    blk = "mossy_stone_bricks" if (x * 7 + y * 3 + z) % 5 == 0 else "stone_bricks"
                    if y % 6 in (3, 4) and (x == cx or z == cz):
                        blk = "glass_pane[north=true,south=true,east=true,west=true]"
                    b.place(x, y, z, blk)
    # overhang ring + crenellations
    for x in range(cx - r - 2, cx + r + 3):
        for z in range(cz - r - 2, cz + r + 3):
            d = math.hypot(x - cx, z - cz)
            if d < r + 1.5:
                b.place(x, h, z, "stone_brick_slab[type=top]" if d >= r + 0.5 else "stone_bricks")
            if r + 0.5 <= d < r + 1.5 and (x + z) % 2 == 0:
                b.place(x, h + 1, z, "stone_brick_wall")
    b.place(cx, 1, cz - r, "air")
    b.place(cx, 2, cz - r, "air")
    b.place(cx, 0, cz - r, "oak_door[facing=north,half=lower]")
    b.place(cx, 1, cz - r, "oak_door[facing=north,half=upper]")
    # pointed roof
    for i in range(r + 2):
        rr = r + 1 - i
        for x in range(cx - rr, cx + rr + 1):
            for z in range(cz - rr, cz + rr + 1):
                if math.hypot(x - cx, z - cz) <= rr:
                    b.place(x, h + 2 + i, z, "deepslate_tiles")
    b.place(cx, h + 2 + r + 2, cz, "lightning_rod")
    return b


def blob(seed: int = 1) -> Build:
    rng = random.Random(seed)
    b = Build()
    blocks = ["stone", "dirt", "oak_planks", "cobblestone", "sand", "red_wool"]
    for x in range(14):
        for y in range(14):
            for z in range(14):
                if rng.random() < 0.85:
                    b.place(x, y, z, rng.choice(blocks))
    return b


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c = cottage()
    builds = {"cottage": c, "cottage_damaged": damaged(c), "tower": tower(), "blob": blob()}
    for name, b in builds.items():
        (OUT / f"{name}.json").write_text(json.dumps(b.to_json()))
        print(f"{name}: {len(b.grid)} blocks")


if __name__ == "__main__":
    main()
