"""A renderer in plain numpy, for machines where the real one (render/viewer, WebGL) cannot run.

It answers the same requests as render/viewer/serve.js (see render/scene.py), so a Scene can use either:

    server = SoftServer(size=768)
    server.ask(op="load", path="build.json")
    server.ask(op="shot", out="a.png", position=[x, y, z], target=[x, y, z], fov=35, up=[0, 1, 0])

Every ray is walked through the block grid until it hits a block. This is much cruder than the real renderer: a
block is one flat colour (the average of its texture; top and sides may differ) inside a simple box (slabs,
carpets, posts, small plants and thin panels get a smaller box; stairs are full cubes), with fixed light per face
and thin lines between blocks. It needs no GPU, no display and no node, and it is slower (a few seconds a picture).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from dsl.blocks import is_full_cube, split
from render.client import VIEWER

TEXTURES = VIEWER / "node_modules" / "prismarine-viewer" / "public" / "textures" / "1.20.1" / "blocks"
MARGIN = 4  # grass around the footprint, as in render.js
GREY = (0.6, 0.6, 0.6)
FOLIAGE = (0.35, 0.68, 0.19)
TINT = {"grass_block": (0.47, 0.75, 0.35), "grass": (0.47, 0.75, 0.35), "tall_grass": (0.47, 0.75, 0.35),
        "fern": (0.47, 0.75, 0.35), "large_fern": (0.47, 0.75, 0.35), "sugar_cane": (0.6, 0.85, 0.45),
        "vine": FOLIAGE, "lily_pad": (0.13, 0.5, 0.19), "water": (0.25, 0.46, 0.89),
        "spruce_leaves": (0.38, 0.6, 0.38), "birch_leaves": (0.5, 0.65, 0.33)}
FIXED = {"redstone_wire": (0.75, 0.05, 0.03), "air": GREY}
SUFFIXES = ("_stairs", "_slab", "_wall", "_fence_gate", "_fence", "_pressure_plate", "_button", "_wall_hanging_sign",
            "_hanging_sign", "_wall_sign", "_sign")
RENAMES = {"_carpet": "_wool", "_bed": "_wool", "_wall_banner": "_wool", "_banner": "_wool", "_pane": "",
           "_wood": "_log", "_hyphae": "_stem", "_door": "_door_bottom"}
ALIASES = {"water": "water_still", "lava": "lava_still", "moss_carpet": "moss_block", "smooth_quartz": "quartz_block_bottom",
           "smooth_sandstone": "sandstone_top", "smooth_red_sandstone": "red_sandstone_top", "wall_torch": "torch",
           "soul_wall_torch": "soul_torch", "redstone_wall_torch": "redstone_torch", "chest": "oak_planks",
           "trapped_chest": "oak_planks", "barrel": "barrel_side", "magma_block": "magma", "snow_block": "snow",
           "powder_snow": "snow", "bookshelf": "bookshelf", "petrified_oak_slab": "oak_planks", "iron_bars": "iron_bars",
           "campfire": "campfire_log", "soul_campfire": "campfire_log", "lantern": "lantern", "cobweb": "cobweb"}
FLAT = ("carpet", "pressure_plate", "rail", "lily_pad", "redstone_wire", "repeater", "comparator", "snow")
POSTS = ("fence", "wall", "iron_bars", "chain", "end_rod", "lightning_rod", "bamboo")
SMALL = ("torch", "lantern", "sapling", "grass", "fern", "dead_bush", "mushroom", "candle", "sea_pickle", "sugar_cane",
         "dandelion", "poppy", "orchid", "allium", "azure_bluet", "tulip", "daisy", "cornflower", "lily_of_the_valley",
         "sunflower", "lilac", "rose_bush", "peony", "wheat", "carrots", "potatoes", "beetroots", "sweet_berry_bush",
         "flower_pot", "lever", "button", "head", "skull", "roots", "fungus", "sprouts", "kelp", "seagrass", "cobweb")


def _mean_colour(path: Path) -> tuple[float, float, float] | None:
    from PIL import Image

    try:
        im = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float64) / 255.0
    except OSError:
        return None
    im = im[: im.shape[1]]  # an animated texture is a strip of frames: keep the first
    alpha = im[..., 3]
    if alpha.sum() < 1e-6:
        return None
    return tuple(float((im[..., k] * alpha).sum() / alpha.sum()) for k in range(3))


def _texture(names: list[str]) -> tuple[float, float, float] | None:
    for n in names:
        p = TEXTURES / f"{n}.png"
        if p.exists():
            c = _mean_colour(p)
            if c:
                return c
    return None


@lru_cache(maxsize=4096)
def colours(name: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """(top, side) colour of a block, from the average of its textures."""
    if name in FIXED:
        return FIXED[name], FIXED[name]
    name0 = name
    for prefix in ("waxed_", "infested_", "potted_"):
        name = name.removeprefix(prefix)
    bases = [ALIASES.get(name, name), name]
    for suffix, to in RENAMES.items():
        if name.endswith(suffix):
            bases.append(name[: -len(suffix)] + to)
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            b = name[: -len(suffix)]
            bases += [b, b + "s", b + "_planks", b + "_block"]
            break
    bases += [name.removesuffix("_block"), name + "_block"]
    side = _texture([v for b in bases for v in (b, b + "_side", b + "_front", b + "_still")]) or GREY
    top = _texture([b + "_top" for b in bases]) or side
    tint = TINT.get(name0) or (FOLIAGE if name0.endswith("_leaves") and name0 not in ("cherry_leaves", "azalea_leaves",
                                                                                      "flowering_azalea_leaves") else None)
    if tint:
        top = tuple(a * b for a, b in zip(top, tint))
        if name0 != "grass_block":
            side = tuple(a * b for a, b in zip(side, tint))
    return top, side


@lru_cache(maxsize=8192)
def box(state: str) -> tuple[float, float, float, float, float, float]:
    """The part of its cell a block fills, as (x0, y0, z0, x1, y1, z1) in 0..1."""
    name, props = split(state)
    tokens = name
    full = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    if name.endswith("_slab"):
        kind = props.get("type", "bottom")
        return full if kind == "double" else (0, 0.5, 0, 1, 1, 1) if kind == "top" else (0, 0, 0, 1, 0.5, 1)
    if name.endswith("_stairs") or is_full_cube(name):
        return full
    along_x = props.get("facing") in ("east", "west")
    if name.endswith("_trapdoor") and props.get("open") != "true":
        return (0, 0.8, 0, 1, 1, 1) if props.get("half") == "top" else (0, 0, 0, 1, 0.2, 1)
    if name.endswith(("_door", "_trapdoor", "_fence_gate", "_wall_sign", "_wall_banner")) or name in ("ladder", "vine"):
        return (0.4, 0, 0, 0.6, 1, 1) if along_x else (0, 0, 0.4, 1, 1, 0.6)
    if name.endswith(("glass_pane",)):
        return (0.42, 0, 0.42, 0.58, 1, 0.58)
    if any(t in tokens for t in SMALL):
        return (0.3, 0, 0.3, 0.7, 0.8, 0.7)
    if any(tokens == t or tokens.endswith("_" + t) or tokens.endswith(t) for t in FLAT):
        return (0, 0, 0, 1, 0.1, 1)
    if any(tokens == t or tokens.endswith("_" + t) for t in POSTS):
        return (0.3, 0, 0.3, 0.7, 1, 0.7)
    if name.endswith("_bed"):
        return (0, 0, 0, 1, 0.56, 1)
    return full


class SoftServer:
    """Stands in for render.scene.ViewServer."""

    name = "soft"

    def __init__(self, size: int = 768) -> None:
        self.size = size
        self.grid: np.ndarray | None = None

    def close(self) -> None:
        self.grid = None

    def ask(self, **req) -> dict:
        if req["op"] == "load":
            return self._load(json.loads(Path(req["path"]).read_text()))
        if req["op"] == "shot":
            if self.grid is None:
                raise RuntimeError("the renderer failed: no build is loaded")
            img = self._shoot(np.array(req["position"], float), np.array(req["target"], float),
                              np.array(req.get("up") or [0, 1, 0], float), float(req.get("fov") or 35))
            from PIL import Image

            Image.fromarray(img).save(req["out"])
            return {"ok": True, "out": req["out"]}
        raise RuntimeError(f"the renderer failed: unknown op {req['op']!r}")

    def _load(self, build: dict) -> dict:
        palette = ["grass_block"] + list(build["palette"])  # entry 0 of the table is the ground
        blocks = np.array([b[:4] for b in build["blocks"]], dtype=np.int64)
        if not len(blocks):
            raise RuntimeError("the renderer failed: empty build (no blocks)")
        lo, hi = blocks[:, :3].min(0), blocks[:, :3].max(0) + 1
        self.origin = np.array([lo[0] - MARGIN, -1, lo[2] - MARGIN], dtype=np.float64)
        shape = (hi[0] - lo[0] + 2 * MARGIN, hi[1] + 1, hi[2] - lo[2] + 2 * MARGIN)
        grid = np.zeros(shape, dtype=np.int32)  # 0 = empty, else palette index + 1
        grid[:, 0, :] = 1
        cell = blocks[:, :3] - self.origin.astype(np.int64)
        grid[cell[:, 0], cell[:, 1], cell[:, 2]] = blocks[:, 3] + 2
        self.grid = grid
        self.boxes = np.array([(0,) * 6] + [box(s) for s in palette], dtype=np.float64)
        cols = [colours(split(s)[0]) for s in palette]
        self.top = np.array([GREY] + [c[0] for c in cols])
        self.side = np.array([GREY] + [c[1] for c in cols])
        return {"ok": True, "min": lo.tolist(), "max": hi.tolist()}

    def _shoot(self, position, target, up, fov) -> np.ndarray:
        n = self.size
        fwd = target - position
        fwd /= np.linalg.norm(fwd) or 1.0
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-6:
            right = np.cross(fwd, np.array([0.0, 0.0, -1.0]))
        right /= np.linalg.norm(right)
        upv = np.cross(right, fwd)
        half = math.tan(math.radians(fov) / 2)
        px = (np.arange(n) + 0.5) / n * 2 - 1
        u, v = np.meshgrid(px * half, -px * half)
        d = fwd + u[..., None] * right + v[..., None] * upv
        d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        o = position - self.origin  # in grid coordinates
        shape = np.array(self.grid.shape, dtype=np.float64)

        # where each ray enters the grid's box
        inv = 1.0 / d
        t1, t2 = (0 - o) * inv, (shape - o) * inv
        t_in = np.minimum(t1, t2).max(1)
        t_out = np.maximum(t1, t2).min(1)
        alive = np.nonzero(t_out > np.maximum(t_in, 0))[0]
        t = np.maximum(t_in[alive], 0) + 1e-6
        dd, ii = d[alive], inv[alive]
        cell = np.clip(np.floor(o + dd * t[:, None]).astype(np.int64), 0, self.grid.shape - np.array(1))
        step = np.sign(dd).astype(np.int64)
        t_next = ((cell + (step > 0)) - o) * ii
        t_delta = np.abs(ii)

        hit_t = np.full(len(d), np.inf)
        hit_axis = np.zeros(len(d), dtype=np.int64)
        hit_id = np.zeros(len(d), dtype=np.int64)
        dims = np.array(self.grid.shape)
        for _ in range(int(dims.sum()) + 3):
            if not len(alive):
                break
            ids = self.grid[cell[:, 0], cell[:, 1], cell[:, 2]]
            cand = np.nonzero(ids)[0]
            done = np.zeros(len(alive), dtype=bool)
            if len(cand):
                b = self.boxes[ids[cand]]
                c0, c1 = cell[cand] + b[:, :3], cell[cand] + b[:, 3:]
                a1, a2 = (c0 - o) * ii[cand], (c1 - o) * ii[cand]
                near, far = np.minimum(a1, a2), np.maximum(a1, a2)
                tn, tf = near.max(1), far.min(1)
                ok = (tf >= tn) & (tn > 1e-4)  # tn <= 0: the camera is inside this block, look through it
                rays = alive[cand[ok]]
                hit_t[rays], hit_axis[rays], hit_id[rays] = tn[ok], near[ok].argmax(1), ids[cand[ok]]
                done[cand[ok]] = True
            axis = t_next.argmin(1)
            rows = np.arange(len(alive))
            cell[rows, axis] += step[rows, axis]
            t_next[rows, axis] += t_delta[rows, axis]
            moved = cell[rows, axis]
            keep = ~done & (moved >= 0) & (moved < dims[axis])
            alive, cell, step, t_next, t_delta, ii = alive[keep], cell[keep], step[keep], t_next[keep], t_delta[keep], ii[keep]

        # sky, then the blocks that were hit
        sky = np.clip(d[:, 1], 0, 1)[:, None]
        img = (1 - sky) * np.array([0.84, 0.91, 1.0]) + sky * np.array([0.55, 0.74, 1.0])
        h = np.nonzero(np.isfinite(hit_t))[0]
        if len(h):
            ax, ids, dh, th = hit_axis[h], hit_id[h], d[h], hit_t[h]
            from_above = (ax == 1) & (dh[:, 1] < 0)
            colour = np.where(from_above[:, None], self.top[ids], self.side[ids])
            light = np.select([from_above, ax == 1, ax == 0], [1.0, 0.55, 0.8], 0.66)
            p = o + dh * th[:, None]
            frac = p - np.floor(p)
            edge = np.minimum(frac, 1 - frac)
            edge[np.arange(len(h)), ax] = 1.0  # the axis the face is across says nothing
            near_edge = (edge.min(1) < 0.05) & (th * math.radians(fov) / n < 0.2)  # lines only where a block is big enough
            img[h] = colour * (light * np.where(near_edge, 0.8, 1.0))[:, None]
        return (np.clip(img, 0, 1).reshape(n, n, 3) * 255).astype(np.uint8)
