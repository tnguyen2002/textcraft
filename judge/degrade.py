"""Deterministic build degradations for known-winner judge-validation pairs (PLAN.md §6).

Every function takes a build ({"palette": [...], "blocks": [[x, y, z, i], ...]}), a level ("mild", "medium",
"severe") and a random.Random, and returns a new, worse build. The original always wins its pair.

    holes          delete a compact region of blocks (a chunk of roof/wall)
    junk           add random floating blocks around the build
    flatten        shape blocks (stairs, slabs, fences, panes, doors...) -> full blocks; remove decorations
    materials      swap block types for random unrelated ones
    proportions    squash or stretch the build along one axis
    size_trap      medium holes + flatten, then pad with plain annex walls so the bad build is BIGGER
"""

from __future__ import annotations

import random

import numpy as np

from dsl import blocks as B

LEVELS = ("mild", "medium", "severe")
Grid = dict  # (x, y, z) -> block string


def to_grid(build: dict) -> Grid:
    pal = build["palette"]
    return {(x, y, z): pal[i] for x, y, z, i in build["blocks"]}


def to_build(grid: Grid) -> dict:
    palette: list[str] = []
    index: dict[str, int] = {}
    blocks = []
    for (x, y, z), b in sorted(grid.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        if b not in index:
            index[b] = len(palette)
            palette.append(b)
        blocks.append([int(x), int(y), int(z), index[b]])
    return {"palette": palette, "blocks": blocks}


def _name(b: str) -> str:
    return b.split("[", 1)[0]


# --- holes ------------------------------------------------------------------------------------------------

HOLE_FRAC = {"mild": 0.08, "medium": 0.20, "severe": 0.40}


def holes(build: dict, level: str, rng: random.Random) -> dict:
    """Delete the blocks nearest a random visible point (upper half, outer shell) until the target fraction."""
    g = to_grid(build)
    pos = np.array(list(g))
    ymid = np.median(pos[:, 1])
    c = pos.mean(0)
    # candidates: upper half, outer half by horizontal distance from the center -> visible from outside
    d = np.hypot(pos[:, 0] - c[0], pos[:, 2] - c[2])
    cand = pos[(pos[:, 1] >= ymid) & (d >= np.median(d))]
    if len(cand) == 0:
        cand = pos
    center = cand[rng.randrange(len(cand))]
    n_remove = int(round(HOLE_FRAC[level] * len(pos)))
    order = np.argsort(((pos - center) ** 2).sum(1), kind="stable")
    for p in pos[order[:n_remove]]:
        del g[tuple(int(v) for v in p)]
    return to_build(g)


# --- floating junk ----------------------------------------------------------------------------------------

JUNK_FRAC = {"mild": 0.03, "medium": 0.06, "severe": 0.15}
JUNK_BLOCKS = ["dirt", "cobblestone", "gravel", "oak_planks", "stone", "sand", "netherrack", "andesite"]


def junk(build: dict, level: str, rng: random.Random) -> dict:
    g = to_grid(build)
    pos = np.array(list(g))
    lo, hi = pos.min(0) - 3, pos.max(0) + 3
    lo[1] = max(int(pos[:, 1].min()) + 2, 2)  # in the air, not on the ground
    hi[1] = max(hi[1], lo[1] + 4)
    n = max(5, int(round(JUNK_FRAC[level] * len(pos))))
    added = tries = 0
    while added < n and tries < n * 50:
        tries += 1
        p = (rng.randint(lo[0], hi[0]), rng.randint(lo[1], hi[1]), rng.randint(lo[2], hi[2]))
        if p in g:
            continue
        g[p] = rng.choice(JUNK_BLOCKS)
        added += 1
    return to_build(g)


# --- flatten detail ---------------------------------------------------------------------------------------

FLATTEN_FRAC = {"mild": 0.35, "medium": 0.70, "severe": 1.0}
_SHAPE_SUFFIXES = ("_stairs", "_slab", "_fence_gate", "_fence", "_wall", "_trapdoor", "_door", "_pane")
_KEEP_TOKENS = {"leaves", "water", "lava"}  # visually full or intentional; never flattened
_DECOR_TOKENS = {
    "lantern", "torch", "pot", "potted", "campfire", "chest", "chain", "bell", "banner", "rod", "cake", "rail",
    "ladder", "vine", "vines", "cobweb", "grass", "fern", "bush", "candle", "button", "lever", "sign", "carpet",
    "poppy", "dandelion", "daisy", "cornflower", "tulip", "orchid", "allium", "bluet", "rose", "lilac", "peony",
    "sunflower", "cluster", "bud", "petals", "head", "skull", "plate", "hook", "pickle", "cauldron", "anvil",
    "lectern", "bed", "torchflower", "valley", "mushroom", "sapling", "azalea", "dripleaf", "lichen", "roots",
}


def _material(name: str) -> str | None:
    """Full-block material for a shape block, e.g. oak_stairs -> oak_planks, stone_brick_wall -> stone_bricks."""
    if name == "iron_bars":
        return "iron_block"
    base = name
    for suf in _SHAPE_SUFFIXES:
        if name.endswith(suf):
            base = name[: -len(suf)]
            break
    else:
        return None
    if base.endswith("_stained_glass") or base == "glass":
        return base
    table = B.table()
    for cand in (base, base + "s", base + "_planks", base + "_block", base.replace("_brick", "_bricks"),
                 base.replace("_tile", "_tiles")):
        if cand in table and B.is_full_cube(cand):
            return cand
    return None


def flatten(build: dict, level: str, rng: random.Random) -> dict:
    g = to_grid(build)
    full = [b for b in g.values() if B.is_full_cube(_name(b))]
    fallback = max(set(full), key=full.count) if full else "stone"
    eligible = []
    for p, b in g.items():
        n = _name(b)
        toks = set(n.split("_"))
        if B.is_full_cube(n) or toks & _KEEP_TOKENS:
            continue
        eligible.append(p)
    rng.shuffle(eligible)
    for p in eligible[: int(round(FLATTEN_FRAC[level] * len(eligible)))]:
        n = _name(g[p])
        if set(n.split("_")) & _DECOR_TOKENS and _material(n) is None:
            del g[p]
        else:
            g[p] = _material(n) or fallback
    return to_build(g)


# --- random materials -------------------------------------------------------------------------------------

CLASH = ["pink_wool", "lime_concrete", "orange_terracotta", "magenta_glazed_terracotta", "yellow_wool",
         "netherrack", "sponge", "cyan_concrete", "red_mushroom_block", "purple_wool", "gold_ore",
         "light_blue_concrete", "melon", "dirt", "honeycomb_block", "slime_block"]


def materials(build: dict, level: str, rng: random.Random) -> dict:
    """mild: swap one secondary block type (2nd-4th most common, >= 2% of blocks); medium: swap the 2 most
    common types; severe: per-block noise from 6 clashing blocks."""
    g = to_grid(build)
    counts: dict[str, int] = {}
    for b in g.values():
        if B.is_full_cube(_name(b)):
            counts[b] = counts.get(b, 0) + 1
    ranked = sorted(counts, key=lambda b: (-counts[b], b))
    if level == "severe":
        pool = rng.sample(CLASH, 6)
        for p, b in g.items():
            if b in counts:
                g[p] = rng.choice(pool)
        return to_build(g)
    if level == "mild":
        total = len(g)
        secondary = [b for b in ranked[1:4] if counts[b] >= 0.02 * total]
        targets = [rng.choice(secondary)] if secondary else ranked[:1]
    else:
        targets = ranked[:2]
    repl = dict(zip(targets, rng.sample(CLASH, len(targets))))
    for p, b in g.items():
        if b in repl:
            g[p] = repl[b]
    return to_build(g)


# --- proportions ------------------------------------------------------------------------------------------

SCALE = {"mild": (0.8, 1.3), "medium": (0.6, 1.7), "severe": (0.4, 2.3)}  # (squash, stretch)


def proportions(build: dict, level: str, rng: random.Random) -> dict:
    """Nearest-neighbour rescale along one axis (squash height, or stretch one horizontal axis)."""
    g = to_grid(build)
    squash, stretch = SCALE[level]
    if rng.random() < 0.5:
        axis, s = 1, squash          # squash vertically
    else:
        axis, s = rng.choice((0, 2)), stretch  # stretch horizontally
    pos = np.array(list(g))
    lo, hi = int(pos[:, axis].min()), int(pos[:, axis].max())
    new_len = max(1, int(round((hi - lo + 1) * s)))
    out: Grid = {}
    # for each new coordinate along the axis, copy the source slice it maps back to
    by_coord: dict[int, list] = {}
    for p, b in g.items():
        by_coord.setdefault(p[axis], []).append((p, b))
    for k in range(new_len):
        src = lo + min(hi - lo, int((k + 0.5) / s))
        for p, b in by_coord.get(src, []):
            q = list(p)
            q[axis] = lo + k
            out[tuple(q)] = b
    return to_build(out)


# --- size trap --------------------------------------------------------------------------------------------

def size_trap(build: dict, level: str, rng: random.Random) -> dict:
    """Damage (holes + flatten at `level`), then pad with plain annex walls so the result has more blocks and a
    larger footprint than the original. `level` sets only the damage; the padding is always large."""
    bad = flatten(holes(build, level, rng), level, rng)
    g = to_grid(bad)
    pos = np.array(list(g))
    lo, hi = pos.min(0), pos.max(0)
    full = [b for b in g.values() if B.is_full_cube(_name(b))]
    filler = max(set(full), key=full.count) if full else "cobblestone"
    target = int(1.6 * len(build["blocks"]))
    h = max(3, int((hi[1] - lo[1] + 1) * 0.6))
    side = rng.choice(("x", "z"))
    # annex: a plain walled box attached to one side, grown until the block target is reached
    depth = 4
    while len(g) < target and depth < 40:
        if side == "x":
            x0, x1, z0, z1 = hi[0] + 1, hi[0] + depth, lo[2], hi[2]
        else:
            x0, x1, z0, z1 = lo[0], hi[0], hi[2] + 1, hi[2] + depth
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                for y in range(0, h):
                    if x in (x0, x1) or z in (z0, z1) or y in (0, h - 1):
                        g[(x, y, z)] = filler
        depth += 3
    return to_build(g)


DEGRADATIONS = {"holes": holes, "junk": junk, "flatten": flatten, "materials": materials,
                "proportions": proportions}
