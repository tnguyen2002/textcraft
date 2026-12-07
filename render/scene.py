"""One build held in a running renderer, to be looked at from any camera (the judge's eyes).

    with Scene(build, out_dir) as scene:
        scene.overview()                                  # [(label, png path)]: from NE, SE, SW, NW and top-down
        scene.view(target=(32, 5, 32), side="s", pitch=20, distance=30)
        scene.cutaway("above", 4)                         # blocks above y = 4 removed, seen from above (a floor plan)
        scene.inside(30, 1, 30, facing="n")               # standing on (30, 1, 30), looking north
        scene.blocks_in(28, 0, 28, 36, 6, 36)             # what blocks are in a box, as text

Coordinates are the build's own (dsl/spec.md): +x east, +z south, +y up, y = 0 the first layer above the ground.
Each picture method returns the PNG's path and a one-line caption of what the picture shows; a request that
cannot be met (a camera inside a solid block, a cut that leaves nothing) raises LookError with the reason.

The pictures come from render/viewer/serve.js (renderer="node": one node process per Scene, started on first use;
it needs the same setup as render/client.py: Node 22, `npm install` in render/viewer, and on macOS a terminal in
the logged-in GUI session) or from render/soft.py (renderer="soft": plain numpy, runs anywhere, much cruder
pictures). renderer="auto" uses node and falls back to soft when node cannot start; Scene.renderer says which.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from render.client import VIEWER, find_node

FOV = 35.0  # degrees, as in render.js: narrow-ish, little perspective distortion
INSIDE_FOV = 85.0  # a wide view for standing inside a room
# compass side -> unit vector (x, z) pointing from the target toward the camera
SIDES = {"n": (0, -1), "ne": (1, -1), "e": (1, 0), "se": (1, 1), "s": (0, 1), "sw": (-1, 1), "w": (-1, 0), "nw": (-1, -1)}
SIDE_NAMES = {"n": "north", "ne": "north-east", "e": "east", "se": "south-east", "s": "south", "sw": "south-west",
              "w": "west", "nw": "north-west"}
CUTS = ("above", "north", "south", "east", "west")


class LookError(ValueError):
    """The requested picture cannot be taken; the message says why, in words the judge can act on."""


class ViewServer:
    """render/viewer/serve.js as a subprocess: load(build file) then shot(camera) any number of times."""

    def __init__(self, size: int = 768, node: str | None = None, timeout: float = 900.0) -> None:
        self.timeout = timeout
        self.proc = subprocess.Popen([node or find_node(), "serve.js", "--size", str(size)], cwd=VIEWER, text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def ask(self, **req) -> dict:
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:  # the process died: its last stderr line says why (as in render.js)
                    err = (self.proc.stderr.read() or "").strip().splitlines()
                    raise RuntimeError(f"the renderer stopped: {err[-1] if err else 'no output'}")
                if line.startswith("@@"):
                    break
        except BrokenPipeError:
            raise RuntimeError("the renderer stopped") from None
        out = json.loads(line[2:])
        if not out.get("ok"):
            raise RuntimeError(f"the renderer failed: {out.get('error')}")
        return out

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"op": "quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.proc.kill()


def block_name(state: str) -> str:
    return state.split("[", 1)[0]


class Scene:
    def __init__(self, build: dict, out_dir: Path, server=None, size: int = 768, renderer: str = "auto") -> None:
        """`server` (anything with ask(**request) and close()) replaces the renderer, for tests."""
        if renderer not in ("auto", "node", "soft"):
            raise ValueError("renderer must be auto, node or soft")
        if not build.get("blocks"):
            raise LookError("the build has no blocks")
        self.build, self.out_dir, self.size = build, Path(out_dir), size
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.server, self.renderer = server, renderer if server is None else getattr(server, "name", "custom")
        self.cells = {(x, y, z): build["palette"][i] for x, y, z, i in build["blocks"]}
        self.lo, self.hi = bounds(build["blocks"])  # hi is exclusive
        self._loaded: tuple | None = None  # the cut the renderer holds now: () is the whole build
        self._tmp = tempfile.TemporaryDirectory()
        self._shots = 0

    def __enter__(self) -> "Scene":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self.server is not None:
            self.server.close()
        self._tmp.cleanup()

    # ---- the renderer -----------------------------------------------------------------------------------------

    def _load(self, cut: tuple, blocks: list) -> None:
        if self._loaded == cut:
            return
        path = Path(self._tmp.name) / "build.json"
        path.write_text(json.dumps({"palette": self.build["palette"], "blocks": blocks}))
        self._loaded = None
        if self.server is None and self.renderer != "soft":
            self.server = ViewServer(self.size)
            try:
                self.server.ask(op="load", path=str(path))
                self._loaded, self.renderer = cut, "node"
                return
            except (RuntimeError, OSError):
                self.server.close()
                self.server = None
                if self.renderer == "node":
                    raise
                self.renderer = "soft"
        if self.server is None:
            from render.soft import SoftServer

            self.server = SoftServer(self.size)
        self.server.ask(op="load", path=str(path))
        self._loaded = cut

    def _shot(self, name: str, position, target, fov: float = FOV, up=(0, 1, 0)) -> Path:
        self._shots += 1
        out = self.out_dir / f"{self._shots:02d}_{name}.png"
        self.server.ask(op="shot", out=str(out), position=list(position), target=list(target), fov=fov, up=list(up))
        return out

    # ---- pictures ---------------------------------------------------------------------------------------------

    def overview(self) -> list[tuple[str, Path]]:
        """The whole build from the four corners (30 degrees above the horizon) and from straight above."""
        self._load((), self.build["blocks"])
        c, dist = centre(self.lo, self.hi), fit_distance(self.lo, self.hi)
        shots = []
        for side in ("ne", "se", "sw", "nw"):
            shots.append((f"from the {SIDE_NAMES[side]}", self._shot(f"overview_{side}", orbit(c, side, 30, dist), c)))
        shots.append(("from straight above (north is up)",
                      self._shot("overview_top", orbit(c, "s", 89.9, dist), c, up=(0, 0, -1))))
        return shots

    def view(self, target, side: str = "s", pitch: float = 20.0, distance: float | None = None) -> tuple[Path, str]:
        """Look at `target` from the given compass side, `pitch` degrees above the horizon, `distance` blocks away
        (default: far enough to see the whole build)."""
        side = check_side(side)
        target = [float(v) for v in target]
        pitch = max(-10.0, min(89.9, float(pitch)))
        dist = fit_distance(self.lo, self.hi) if distance is None else max(2.0, min(400.0, float(distance)))
        self._load((), self.build["blocks"])
        up = (0, 0, -1) if pitch > 85 else (0, 1, 0)
        path = self._shot(f"view_{side}", orbit(target, side, pitch, dist), target, up=up)
        return path, (f"Looking at ({target[0]:g}, {target[1]:g}, {target[2]:g}) from the {SIDE_NAMES[side]}, "
                      f"{pitch:g} degrees above the horizon, {dist:.0f} blocks away.")

    def cutaway(self, remove: str, position: int) -> tuple[Path, str]:
        """Remove every block beyond `position` on one side and look at what is left from that side.

        remove="above": blocks with y > position go, seen from straight above (a floor plan of that level).
        remove="south": blocks with z > position go, seen from the south (a section); likewise north (z < position),
        east (x > position), west (x < position)."""
        if remove not in CUTS:
            raise LookError(f"remove must be one of {', '.join(CUTS)}")
        position = int(round(float(position)))
        axis, keep = {"above": (1, lambda v: v <= position), "south": (2, lambda v: v <= position),
                      "north": (2, lambda v: v >= position), "east": (0, lambda v: v <= position),
                      "west": (0, lambda v: v >= position)}[remove]
        blocks = [b for b in self.build["blocks"] if keep(b[axis])]
        if not blocks:
            raise LookError(f"nothing is left: the build spans {'xyz'[axis]} = {self.lo[axis]}..{self.hi[axis] - 1}")
        if len(blocks) == len(self.build["blocks"]):
            raise LookError(f"that removes nothing: the build spans {'xyz'[axis]} = {self.lo[axis]}..{self.hi[axis] - 1}")
        lo, hi = bounds(blocks)
        self._load((remove, position), blocks)
        c, dist = centre(lo, hi), fit_distance(lo, hi)
        if remove == "above":
            path = self._shot(f"cut_above_{position}", orbit(c, "s", 89.9, dist), c, up=(0, 0, -1))
            return path, f"Everything above y = {position} removed, seen from straight above (north is up)."
        side = remove[0]
        path = self._shot(f"cut_{remove}_{position}", orbit(c, side, 15, dist), c)
        return path, (f"Everything {remove} of {'xyz'[axis]} = {position} removed, seen from the {remove}, "
                      "15 degrees above the horizon.")

    def inside(self, x, y, z, facing: str = "n", pitch: float = 0.0) -> tuple[Path, str]:
        """Stand on block position (x, y, z) (feet level) and look toward `facing`, as a player would."""
        facing = check_side(facing)
        x, y, z = (int(math.floor(float(v))) for v in (x, y, z))
        pitch = max(-80.0, min(80.0, float(pitch)))
        moved = ""
        if not self._fits(x, y, z):  # a near miss is the usual case: stand on the nearest free position instead
            near = sorted(((dx, dy, dz) for dx in range(-4, 5) for dy in range(-2, 3) for dz in range(-4, 5)),
                          key=lambda d: (d[0] ** 2 + 4 * d[1] ** 2 + d[2] ** 2))
            spot = next(((x + dx, y + dy, z + dz) for dx, dy, dz in near if self._fits(x + dx, y + dy, z + dz)), None)
            if spot is None:
                raise LookError(f"({x}, {y}, {z}) is inside solid blocks ({block_name(self.cells[(x, y, z)]) if (x, y, z) in self.cells else 'above it'}) "
                                "and there is no free position within 4 blocks; use cutaway or blocks_in to find the room")
            moved = f" ({x}, {y}, {z}) is inside a block, so this is the nearest free position."
            x, y, z = spot
        self._load((), self.build["blocks"])
        eye = (x + 0.5, y + 1.62, z + 0.5)
        dx, dz = SIDES[facing]
        n = math.hypot(dx, dz)
        p = math.radians(pitch)
        look = (eye[0] + dx / n * math.cos(p), eye[1] + math.sin(p), eye[2] + dz / n * math.cos(p))  # north is -z
        path = self._shot(f"inside_{x}_{y}_{z}_{facing}", eye, look, fov=INSIDE_FOV)
        return path, f"Standing on ({x}, {y}, {z}) at player eye height, looking {SIDE_NAMES[facing]}.{moved}"

    def _fits(self, x: int, y: int, z: int) -> bool:
        """Is there room for a player standing on (x, y, z): feet and head both clear of full blocks?"""
        return y >= 0 and not any((s := self.cells.get((x, y + dy, z))) is not None and is_solid(block_name(s))
                                  for dy in (0, 1))

    # ---- text -------------------------------------------------------------------------------------------------

    def blocks_in(self, x1, y1, z1, x2, y2, z2, limit: int = 15) -> str:
        """Count the blocks in a box (inclusive corners), most common first."""
        a, b = [int(round(float(v))) for v in (x1, y1, z1)], [int(round(float(v))) for v in (x2, y2, z2)]
        lo, hi = [min(p, q) for p, q in zip(a, b)], [max(p, q) for p, q in zip(a, b)]
        volume = math.prod(h - l + 1 for l, h in zip(lo, hi))
        counts = Counter(block_name(s) for (x, y, z), s in self.cells.items()
                         if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2])
        filled = sum(counts.values())
        if not filled:
            return f"The box holds {volume} positions, all empty."
        top = ", ".join(f"{name} x{n}" for name, n in counts.most_common(limit))
        more = f", and {len(counts) - limit} more types" if len(counts) > limit else ""
        return f"The box holds {volume} positions: {volume - filled} empty, {filled} blocks: {top}{more}."

    def facts(self, limit: int = 20) -> str:
        """Exact facts a picture cannot give: the build's extent and what it is made of."""
        size = [h - l for l, h in zip(self.lo, self.hi)]
        counts = Counter(block_name(s) for s in self.cells.values())
        top = ", ".join(f"{name} x{n}" for name, n in counts.most_common(limit))
        more = f", and {len(counts) - limit} more types" if len(counts) > limit else ""
        return (f"Extent: x = {self.lo[0]}..{self.hi[0] - 1}, y = {self.lo[1]}..{self.hi[1] - 1}, "
                f"z = {self.lo[2]}..{self.hi[2] - 1} ({size[0]} wide east-west, {size[1]} tall, {size[2]} deep "
                f"north-south).\n{len(self.cells)} blocks of {len(counts)} types: {top}{more}.")


# ---- geometry ---------------------------------------------------------------------------------------------------

def bounds(blocks: list) -> tuple[list[int], list[int]]:
    lo = [min(b[k] for b in blocks) for k in range(3)]
    hi = [max(b[k] for b in blocks) + 1 for k in range(3)]
    return lo, hi


def centre(lo, hi) -> list[float]:
    return [(l + h) / 2 for l, h in zip(lo, hi)]


def fit_distance(lo, hi, fov: float = FOV) -> float:
    """Camera distance from the box's centre at which its bounding sphere fills the view (as render.js frames)."""
    radius = 0.5 * math.hypot(*(h - l for l, h in zip(lo, hi)))
    return max(4.0, radius / math.sin(math.radians(fov / 2)) * 1.02)


def orbit(target, side: str, pitch: float, distance: float) -> list[float]:
    """Camera position `distance` from `target`, on the given compass side, `pitch` degrees above the horizon."""
    dx, dz = SIDES[side]
    n = math.hypot(dx, dz)
    p = math.radians(pitch)
    return [target[0] + distance * math.cos(p) * dx / n, target[1] + distance * math.sin(p),
            target[2] + distance * math.cos(p) * dz / n]


def check_side(side: str) -> str:
    side = str(side).strip().lower()
    side = {v: k for k, v in SIDE_NAMES.items()}.get(side.replace(" ", "-"), side)
    if side not in SIDES:
        raise LookError(f"the direction must be one of {', '.join(SIDES)}")
    return side


def is_solid(name: str) -> bool:
    """Would a camera at this block's position be inside it? (Full cubes, by the DSL's shape heuristic.)"""
    from dsl.blocks import is_full_cube

    return is_full_cube(name)
