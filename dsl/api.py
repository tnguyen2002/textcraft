"""Build API: the two functions a generated program can call, operating on a fixed voxel grid.

safeSetBlock and safeFill mirror the helpers in mc-bench/orchestrator's mineflayer.py, which wrap the vanilla
/setblock and /fill commands (same names, argument order and modes), but write into this grid instead of a
live server.

Coordinates: x = east(+)/west(-), y = up (y=0 is the first layer above ground), z = south(+)/north(-).
The grid spans 0 <= x, y, z < size. All ranges are inclusive. Voxels outside the grid are silently
clipped and counted in stats["clipped"].

See dsl/spec.md for the model-facing documentation.
"""

from __future__ import annotations

import math

import numpy as np

from . import blocks as B
from . import entities as E


class DSLError(Exception):
    """Raised for invalid calls (bad block, bad argument). Message is shown to the model.

    In a program these are warnings, not errors: the sandbox skips the call, records the message and carries
    on (as a failed /setblock or /fill command would on a real server). See dsl.sandbox.namespace."""


class DSLLimit(DSLError):
    """A resource limit was hit (too many block writes). Unlike other DSLErrors, this stops the program."""


def _int(v, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise DSLError(f"{name} must be a number, got {type(v).__name__}")
    if isinstance(v, float):
        if not math.isfinite(v):
            raise DSLError(f"{name} must be finite")
        return int(math.floor(v + 0.5))
    return v


MAX_FRAMES = 16
MIN_FRAME_TICKS, MAX_FRAME_TICKS = 2, 200
MAX_ANIMATED = 20_000  # animated positions × frames: each becomes a /setblock line in the game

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


class Grid:
    def __init__(self, size: int = 64, max_writes: int = 20_000_000) -> None:
        self.size = size
        self.idx = np.zeros((size, size, size), dtype=np.int32)  # [x, y, z]; 0 = air
        self.palette: list[str | None] = [None]
        self._index: dict[str | None, int] = {None: 0}
        self.clipped = 0
        self.writes = 0
        self.ops = 0
        self.max_writes = max_writes
        # animation (frame()): the grid before the first frame, and each finished frame's grid and duration
        self._base: np.ndarray | None = None
        self.frames: list[np.ndarray] = []
        self.frame_ticks: list[int] = []
        self._ticks = 0
        self.entities: list[dict] = []  # summon(): see dsl.entities

    # --- internals ------------------------------------------------------------------------------

    def _block(self, block, **props) -> int:
        try:
            c = B.canonical(block, **props)
        except B.BlockError as e:
            raise DSLError(str(e)) from None
        if c not in self._index:
            self._index[c] = len(self.palette)
            self.palette.append(c)
        return self._index[c]

    def _count(self, n: int) -> None:
        self.ops += 1
        self.writes += n
        if self.writes > self.max_writes:
            raise DSLLimit(f"too many block writes (> {self.max_writes:,}); simplify the program")

    def _box(self, x1, y1, z1, x2, y2, z2):
        """Inclusive integer box, sorted. Returns (lo, hi) arrays (hi inclusive), unclipped."""
        a = [_int(v, n) for v, n in zip((x1, y1, z1), ("x1", "y1", "z1"))]
        b = [_int(v, n) for v, n in zip((x2, y2, z2), ("x2", "y2", "z2"))]
        lo = [min(p, q) for p, q in zip(a, b)]
        hi = [max(p, q) for p, q in zip(a, b)]
        return lo, hi

    # --- public API (the names a program can call) ----------------------------------------------

    def safeSetBlock(self, x, y, z, blockType, options=None) -> None:
        """One block, like /setblock. options: {"blockStates": {...}, "mode": "replace" | "destroy" | "keep",
        "replaceFilter": ...} (replaceFilter is not part of /setblock; it is accepted because programs write it,
        and it means what it means for safeFill: only replace a block of that type)."""
        self.safeFill(x, y, z, x, y, z, blockType, options, _modes=SET_MODES)

    def safeFill(self, x1, y1, z1, x2, y2, z2, blockType, options=None, *, _modes=FILL_MODES,
                 _allowed=("blockStates", "mode", "replaceFilter")) -> None:
        """A box with inclusive corners, like /fill. options: {"blockStates": {...}, "mode": ..., "replaceFilter": ...};
        modes: replace (with replaceFilter, only that block type), destroy, keep (only empty positions),
        outline (the 6 faces), hollow (the 6 faces, interior set to air)."""
        states, mode, only = _options(options, _modes, _allowed)
        val = self._block(_name(blockType), **states)
        lo, hi = self._box(x1, y1, z1, x2, y2, z2)
        vol = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)
        self._count(vol)
        clo, chi = [max(0, v) for v in lo], [min(self.size - 1, v) for v in hi]
        if any(a > b for a, b in zip(clo, chi)):
            self.clipped += vol
            return
        self.clipped += vol - (chi[0] - clo[0] + 1) * (chi[1] - clo[1] + 1) * (chi[2] - clo[2] + 1)
        view = self.idx[clo[0]:chi[0] + 1, clo[1]:chi[1] + 1, clo[2]:chi[2] + 1]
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
            want = self._block(_name(only))
            name = None if want == 0 else self.palette[want]
            ids = [i for i, b in enumerate(self.palette)
                   if (b is None and name is None) or (b is not None and name is not None
                                                       and (b == name or b.split("[")[0] == name))]
            view[np.isin(view, ids)] = val
        else:  # replace / destroy
            view[...] = val

    # --- entities -------------------------------------------------------------------------------

    def summon(self, x, y, z, entityType, options=None) -> None:
        """One entity (an armor stand, a villager, an animal), like /summon: it stands at the centre of cell
        x, z with its feet at height y. Entities are not part of the grid and are the same in every frame."""
        if len(self.entities) >= E.MAX_ENTITIES:
            raise DSLError(f"too many entities (at most {E.MAX_ENTITIES})")
        self.entities.append(E.validate(x, y, z, entityType, options, self.size))

    # --- animation ------------------------------------------------------------------------------

    def frame(self, ticks=10) -> None:
        """Start the next animation frame. The first call keeps everything built so far as the static part;
        each frame then starts again from that static part, and the building calls after frame() draw what
        this frame shows on top of it. `ticks` is how long the frame stays up (20 ticks = 1 second).
        In the game the frames play in a loop."""
        t = _int(ticks, "ticks")
        if not MIN_FRAME_TICKS <= t <= MAX_FRAME_TICKS:
            raise DSLError(f"ticks must be between {MIN_FRAME_TICKS} and {MAX_FRAME_TICKS}, got {t}")
        if len(self.frames) + (self._base is not None) >= MAX_FRAMES:
            raise DSLLimit(f"too many frames (at most {MAX_FRAMES})")
        if self._base is None:
            self._base = self.idx.copy()
        else:
            self.frames.append(self.idx)
            self.frame_ticks.append(self._ticks)
            self.idx = self._base.copy()
        self._ticks = t

    def close_frames(self) -> None:
        """End of the program: keep the last frame. Leaves self.idx on frame 0 (what a still picture shows)."""
        if self._base is None:
            return
        self.frames.append(self.idx)
        self.frame_ticks.append(self._ticks)
        self.idx = self.frames[0]

    def animation(self) -> dict | None:
        """{"ticks": [per frame], "frames": [[[x, y, z, block], ...] per frame]}: for every position that is not the
        same in all frames, its block in each frame ("air" for empty). None for a still build or one whose frames
        are all the same."""
        if len(self.frames) < 2:
            return None
        stack = np.stack(self.frames)
        moving = np.argwhere((stack != stack[0]).any(axis=0))
        if not len(moving):
            return None
        if len(moving) * len(self.frames) > MAX_ANIMATED:
            raise DSLError(f"the animation changes too many blocks ({len(moving):,} positions × {len(self.frames)} "
                           f"frames; keep it under {MAX_ANIMATED:,}): animate a smaller part")
        frames = []
        for g in self.frames:
            vals = g[moving[:, 0], moving[:, 1], moving[:, 2]]
            frames.append([[int(x), int(y), int(z), self.palette[v] or "air"] for (x, y, z), v in zip(moving, vals)])
        return {"ticks": list(self.frame_ticks), "frames": frames}

    # --- post-processing + export ---------------------------------------------------------------

    def finalize(self) -> None:
        """Auto block states: door/tall-plant halves, and pane/fence/wall connections (in every frame)."""
        grids = self.frames or [self.idx]
        for i, g in enumerate(grids):
            self.idx = g
            self._two_tall()
            self._connections()
            grids[i] = self.idx
        self.idx = grids[0]

    def _ids_where(self, pred) -> list[int]:
        return [i for i, b in enumerate(self.palette) if b is not None and pred(b)]

    def _two_tall(self) -> None:
        def free(name: str, above: str | None) -> bool:
            """May the upper half of `name` go where `above` is? A plant only grows into empty space. A door
            takes the place of whatever is there, since programs fill the wall and then set the door at the
            bottom, and a door with a wall block for its top half is never what was meant; only another
            door (a half the program wrote itself) is left alone."""
            return above is None or (name.endswith("_door") and not B.split(above)[0].endswith("_door"))

        # a lower half written out (`iron_door[half=lower]`) without its upper half: the program placed the door
        # once at the bottom, as told, but named the half, so its upper half is still missing
        lower = self._ids_where(lambda b: B.is_two_tall(B.split(b)[0]) and B.split(b)[1].get("half") == "lower")
        for x, y, z in np.argwhere(np.isin(self.idx, lower)) if lower else []:
            name, props = B.split(self.palette[self.idx[x, y, z]])
            if y + 1 < self.size and free(name, self.palette[self.idx[x, y + 1, z]]):
                self.idx[x, y + 1, z] = self._block(B.join(name, {**props, "half": "upper"}))
        ids = self._ids_where(lambda b: B.is_two_tall(B.split(b)[0]) and "half" not in B.split(b)[1])
        if not ids:
            return
        pos = np.argwhere(np.isin(self.idx, ids))
        pos = pos[np.lexsort((pos[:, 2], pos[:, 0], pos[:, 1]))]  # by y ascending
        done_upper: set[tuple[int, int, int]] = set()
        for x, y, z in pos:
            if (x, y, z) in done_upper:
                continue
            name, props = B.split(self.palette[self.idx[x, y, z]])
            self.idx[x, y, z] = self._block(B.join(name, {**props, "half": "lower"}))
            if y + 1 < self.size:
                above = self.palette[self.idx[x, y + 1, z]]
                if above == B.join(name, props) or free(name, above):
                    self.idx[x, y + 1, z] = self._block(B.join(name, {**props, "half": "upper"}))
                    done_upper.add((x, y + 1, z))

    def _connections(self) -> None:
        sides = {"north": (0, 0, -1), "south": (0, 0, 1), "east": (1, 0, 0), "west": (-1, 0, 0)}
        ids = self._ids_where(lambda b: B.connect_kind(B.split(b)[0]) is not None
                              and not (set(B.split(b)[1]) & set(sides)))
        if not ids:
            return
        info: dict[int, tuple] = {}  # palette index -> (name, kind, full, gate); palette grows below

        def look(i: int) -> tuple:
            if i not in info:
                n = self.palette[i]
                n = None if n is None else B.split(n)[0]
                info[i] = (n, n and B.connect_kind(n), n is not None and B.is_full_cube(n),
                           n is not None and n.endswith("_fence_gate"))
            return info[i]

        S = self.size
        for x, y, z in np.argwhere(np.isin(self.idx, ids)):
            cur = self.idx[x, y, z]
            name, props = B.split(self.palette[cur])
            kind = look(cur)[1]
            conn = {}
            for side, (dx, dy, dz) in sides.items():
                nx, nz = x + dx, z + dz
                if not (0 <= nx < S and 0 <= nz < S):
                    conn[side] = False
                    continue
                nb_name, k, nb_full, nb_gate = look(int(self.idx[nx, y, nz]))
                if kind == "fence":
                    ok = nb_full or nb_gate or (k == "fence" and ("nether" in nb_name) == ("nether" in name))
                else:  # pane / wall
                    ok = nb_full or k in ("pane", "wall") or (kind == "wall" and nb_gate)
                conn[side] = bool(ok)
            new = dict(props)
            if kind == "wall":
                for side, ok in conn.items():
                    new[side] = "low" if ok else "none"
                if "up" not in props:
                    straight = (conn["north"] and conn["south"] and not conn["east"] and not conn["west"]) or \
                               (conn["east"] and conn["west"] and not conn["north"] and not conn["south"])
                    above_empty = y + 1 >= S or self.idx[x, y + 1, z] == 0
                    new["up"] = "false" if (straight and above_empty) else "true"
            else:
                for side, ok in conn.items():
                    new[side] = "true" if ok else "false"
            self.idx[x, y, z] = self._block(B.join(name, new))

    def to_build(self) -> dict:
        """Build JSON: {"palette": [...], "blocks": [[x, y, z, i], ...]} with only used, non-air blocks."""
        pos = np.argwhere(self.idx > 0)
        vals = self.idx[pos[:, 0], pos[:, 1], pos[:, 2]] if len(pos) else np.zeros(0, dtype=np.int32)
        used, inv = np.unique(vals, return_inverse=True)
        palette = [self.palette[i] for i in used]
        blocks = np.concatenate([pos, inv.reshape(-1, 1)], axis=1).astype(int).tolist() if len(pos) else []
        return {"palette": palette, "blocks": blocks}
