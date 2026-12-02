"""Build DSL: the functions a generated program can call, operating on a fixed voxel grid.

Coordinates: x = east(+)/west(-), y = up (y=0 is the first layer above ground), z = south(+)/north(-).
The grid spans 0 <= x, y, z < size. All ranges are inclusive. Voxels outside the grid are silently
clipped and counted in stats["clipped"].

hollow=True always means "place only the outer shell and leave the interior untouched".

See dsl/spec.md for the model-facing documentation.
"""

from __future__ import annotations

import math

import numpy as np

from . import blocks as B


class DSLError(Exception):
    """Raised for invalid calls (bad block, bad argument). Message is shown to the model."""


def _int(v, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise DSLError(f"{name} must be a number, got {type(v).__name__}")
    if isinstance(v, float):
        if not math.isfinite(v):
            raise DSLError(f"{name} must be finite")
        return int(math.floor(v + 0.5))
    return v


def _num(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise DSLError(f"{name} must be a finite number")
    return float(v)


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
            raise DSLError(f"too many block writes (> {self.max_writes:,}); simplify the program")

    def _box(self, x1, y1, z1, x2, y2, z2):
        """Inclusive integer box, sorted. Returns (lo, hi) arrays (hi inclusive), unclipped."""
        a = [_int(v, n) for v, n in zip((x1, y1, z1), ("x1", "y1", "z1"))]
        b = [_int(v, n) for v, n in zip((x2, y2, z2), ("x2", "y2", "z2"))]
        lo = [min(p, q) for p, q in zip(a, b)]
        hi = [max(p, q) for p, q in zip(a, b)]
        return lo, hi

    def _write_box(self, lo, hi, val: int) -> None:
        vol = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)
        self._count(vol)
        clo = [max(0, v) for v in lo]
        chi = [min(self.size - 1, v) for v in hi]
        if any(l > h for l, h in zip(clo, chi)):
            self.clipped += vol
            return
        inside = (chi[0] - clo[0] + 1) * (chi[1] - clo[1] + 1) * (chi[2] - clo[2] + 1)
        self.clipped += vol - inside
        self.idx[clo[0]:chi[0] + 1, clo[1]:chi[1] + 1, clo[2]:chi[2] + 1] = val

    def _write_points(self, pts: np.ndarray, val: int) -> None:
        """pts: (N, 3) int array of x, y, z."""
        if len(pts) == 0:
            return
        self._count(len(pts))
        ok = np.all((pts >= 0) & (pts < self.size), axis=1)
        self.clipped += int((~ok).sum())
        p = pts[ok]
        self.idx[p[:, 0], p[:, 1], p[:, 2]] = val

    # --- public DSL -----------------------------------------------------------------------------

    def place(self, x, y, z, block, **props) -> None:
        val = self._block(block, **props)
        self._write_points(np.array([[_int(x, "x"), _int(y, "y"), _int(z, "z")]]), val)

    def fill(self, x1, y1, z1, x2, y2, z2, block, hollow=False) -> None:
        val = self._block(block)
        lo, hi = self._box(x1, y1, z1, x2, y2, z2)
        if not hollow:
            self._write_box(lo, hi, val)
            return
        for axis in range(3):  # two faces per axis
            for side in (lo[axis], hi[axis]):
                flo, fhi = list(lo), list(hi)
                flo[axis] = fhi[axis] = side
                self._write_box(flo, fhi, val)

    def walls(self, x1, y1, z1, x2, y2, z2, block) -> None:
        """The four vertical side walls of a box (no floor, no ceiling)."""
        val = self._block(block)
        lo, hi = self._box(x1, y1, z1, x2, y2, z2)
        for axis in (0, 2):
            for side in (lo[axis], hi[axis]):
                flo, fhi = list(lo), list(hi)
                flo[axis] = fhi[axis] = side
                self._write_box(flo, fhi, val)

    def clear(self, x1, y1, z1, x2, y2, z2) -> None:
        lo, hi = self._box(x1, y1, z1, x2, y2, z2)
        self._write_box(lo, hi, 0)

    def line(self, x1, y1, z1, x2, y2, z2, block) -> None:
        val = self._block(block)
        a = np.array([_int(x1, "x1"), _int(y1, "y1"), _int(z1, "z1")], dtype=float)
        b = np.array([_int(x2, "x2"), _int(y2, "y2"), _int(z2, "z2")], dtype=float)
        n = int(np.abs(b - a).max())
        t = np.linspace(0.0, 1.0, n + 1) if n > 0 else np.zeros(1)
        pts = np.floor(a[None, :] + t[:, None] * (b - a)[None, :] + 0.5).astype(np.int64)
        self._write_points(np.unique(pts, axis=0), val)

    @staticmethod
    def _disc(r: float, hollow: bool) -> np.ndarray:
        """(M, 2) integer offsets of a filled disc (or 1-thick ring) of radius r."""
        R = int(math.ceil(r)) + 1
        u, v = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1), indexing="ij")
        inside = u * u + v * v <= r * r + r
        if hollow:
            pad = np.pad(inside, 1)
            interior = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
            inside = inside & ~interior
        return np.stack([u[inside], v[inside]], axis=1)

    def cylinder(self, cx, cy, cz, r, h, block, hollow=False, axis="y") -> None:
        """Cylinder of radius r and length h starting at (cx, cy, cz) and extending along +axis."""
        val = self._block(block)
        c = np.array([_int(cx, "cx"), _int(cy, "cy"), _int(cz, "cz")])
        r = _num(r, "r")
        h = _int(h, "h")
        if r < 0 or h < 1:
            raise DSLError("cylinder needs r >= 0 and h >= 1")
        if axis not in ("x", "y", "z"):
            raise DSLError("axis must be 'x', 'y' or 'z'")
        ax = "xyz".index(axis)
        others = [i for i in range(3) if i != ax]
        disc = self._disc(r, hollow)
        n = len(disc)
        pts = np.zeros((n * h, 3), dtype=np.int64)
        pts[:, ax] = np.repeat(np.arange(h), n)
        pts[:, others[0]] = np.tile(disc[:, 0], h)
        pts[:, others[1]] = np.tile(disc[:, 1], h)
        self._write_points(pts + c, val)

    def _ball(self, cx, cy, cz, r, block, hollow, ymin_rel: int | None):
        val = self._block(block)
        c = np.array([_int(cx, "cx"), _int(cy, "cy"), _int(cz, "cz")])
        r = _num(r, "r")
        if r < 0:
            raise DSLError("radius must be >= 0")
        R = int(math.ceil(r)) + 1
        g = np.arange(-R, R + 1)
        u, v, w = np.meshgrid(g, g, g, indexing="ij")
        inside = u * u + v * v + w * w <= r * r + r
        if hollow:
            p = np.pad(inside, 1)
            interior = (p[:-2, 1:-1, 1:-1] & p[2:, 1:-1, 1:-1] & p[1:-1, :-2, 1:-1]
                        & p[1:-1, 2:, 1:-1] & p[1:-1, 1:-1, :-2] & p[1:-1, 1:-1, 2:])
            inside &= ~interior
        if ymin_rel is not None:
            inside &= v >= ymin_rel
        pts = np.stack([u[inside], v[inside], w[inside]], axis=1)
        self._write_points(pts + c, val)

    def sphere(self, cx, cy, cz, r, block, hollow=False) -> None:
        self._ball(cx, cy, cz, r, block, hollow, None)

    def dome(self, cx, cy, cz, r, block, hollow=False) -> None:
        """Upper half of a sphere: layers cy .. cy+r."""
        self._ball(cx, cy, cz, r, block, hollow, 0)

    def roof_gable(self, x1, z1, x2, z2, y, block, axis="x", overhang=0, gable=None) -> None:
        """Gable roof over the footprint x1..x2, z1..z2, with its lowest (eave) layer at height y.

        The ridge runs along `axis`. With a *_stairs block, slopes get stairs facing up toward the ridge and
        a single-row ridge gets the matching slab. With any other block, the roof is stepped full blocks.
        `overhang` extends the roof past the footprint on all sides. If `gable` is a block, the triangular
        end walls under the roof at the two ends of the ridge are filled with it.
        """
        if axis not in ("x", "z"):
            raise DSLError("roof_gable axis must be 'x' or 'z'")
        name = B.split(block)[0] if isinstance(block, str) else ""
        stairs = name.endswith("_stairs")
        o = _int(overhang, "overhang")
        lo_x, hi_x = sorted((_int(x1, "x1"), _int(x2, "x2")))
        lo_z, hi_z = sorted((_int(z1, "z1"), _int(z2, "z2")))
        y = _int(y, "y")
        # a = along the ridge, s = across the slope
        if axis == "x":
            a_lo, a_hi, s_lo, s_hi = lo_x - o, hi_x + o, lo_z - o, hi_z + o
            up_low, up_high = "south", "north"  # stairs on the low-z slope ascend toward +z
            wall_lo, wall_hi, s_min, s_max = lo_x, hi_x, lo_z, hi_z
        else:
            a_lo, a_hi, s_lo, s_hi = lo_z - o, hi_z + o, lo_x - o, hi_x + o
            up_low, up_high = "east", "west"
            wall_lo, wall_hi, s_min, s_max = lo_z, hi_z, lo_x, hi_x
        if stairs:
            low_val = self._block(block, facing=up_low, half="bottom")
            high_val = self._block(block, facing=up_high, half="bottom")
            slab = name[: -len("_stairs")] + "_slab"
            ridge_val = self._block(slab, type="bottom") if slab in B.table() else low_val
        else:
            low_val = high_val = ridge_val = self._block(block)
        gable_val = self._block(gable) if gable is not None else None

        def row(s: int, yy: int, val: int):
            if axis == "x":
                self._write_box([a_lo, yy, s], [a_hi, yy, s], val)
            else:
                self._write_box([s, yy, a_lo], [s, yy, a_hi], val)

        i = 0
        while s_lo + i <= s_hi - i:
            yy = y + i
            if s_lo + i == s_hi - i:
                row(s_lo + i, yy, ridge_val)
            else:
                row(s_lo + i, yy, low_val)
                row(s_hi - i, yy, high_val)
            if gable_val is not None:
                g_lo, g_hi = max(s_lo + i + 1, s_min), min(s_hi - i - 1, s_max)
                if g_lo <= g_hi:
                    for wa in (wall_lo, wall_hi):
                        if axis == "x":
                            self._write_box([wa, yy, g_lo], [wa, yy, g_hi], gable_val)
                        else:
                            self._write_box([g_lo, yy, wa], [g_hi, yy, wa], gable_val)
            i += 1
            if i > 4 * self.size:
                break

    # --- post-processing + export ---------------------------------------------------------------

    def finalize(self) -> None:
        """Auto block states: door/tall-plant halves, and pane/fence/wall connections."""
        self._two_tall()
        self._connections()

    def _ids_where(self, pred) -> list[int]:
        return [i for i, b in enumerate(self.palette) if b is not None and pred(b)]

    def _two_tall(self) -> None:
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
                if above is None or above == B.join(name, props):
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
