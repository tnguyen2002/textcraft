"""Python entry point for the renderer: render build JSON files in chunks of fresh node processes.

A single long renderer process slows down (event listeners accumulate per build) until a build hits the
render timeout, so we render at most `chunk` builds per process and skip builds already rendered.

    from render.client import render_builds
    failed = render_builds(paths, out_dir)    # names of builds that failed to render
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

VIEWER = Path(__file__).resolve().parent / "viewer"


def render_builds(paths, out_dir, chunk: int = 50, node: str | None = None) -> list[str]:
    node22 = "/opt/homebrew/opt/node@22/bin/node"  # the native gl/canvas modules are built for Node 22
    node = node or os.environ.get("TEXTCRAFT_NODE") or (node22 if os.path.exists(node22) else "node")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [str(Path(p).resolve()) for p in paths if not (out_dir / f"{Path(p).stem}.png").exists()]
    failed: list[str] = []
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        p = subprocess.run([node, "render.js", "--out", str(out_dir), "--skip-existing", *batch], cwd=VIEWER,
                           capture_output=True, text=True)
        if p.returncode not in (0, 2):
            raise RuntimeError(f"renderer crashed: {(p.stderr or p.stdout).strip()[-500:]}")
        failed += [line.split()[1].rstrip(":") for line in p.stderr.splitlines() if line.startswith("FAILED ")]
        print(f"  rendered {min(i + chunk, len(todo))}/{len(todo)}", flush=True)
    return failed
