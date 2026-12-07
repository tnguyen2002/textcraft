"""Python entry point for the renderer: render build JSON files in chunks of fresh node processes.

A single long renderer process slows down (event listeners accumulate per build) until a build hits the
render timeout, so we render at most `chunk` builds per process and skip builds already rendered.

    from render.client import render_builds
    failed = render_builds(paths, out_dir)    # names of builds that failed to render
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

VIEWER = Path(__file__).resolve().parent / "viewer"
PNG = b"\x89PNG\r\n\x1a\n"
BUILD_TIMEOUT = 900.0  # seconds one build may take before its node process is killed (a 128 grid takes ~5 s idle)

# render_sheet calls running at once in this process. One render keeps about 3 cores busy (the main thread plus
# 4 meshing threads) and holds 1-4 GB for a 128 grid, so callers with many threads must not all render together.
JOBS = int(os.environ.get("TEXTCRAFT_RENDER_JOBS") or max(1, min(4, (os.cpu_count() or 4) // 3)))
_slots = threading.BoundedSemaphore(JOBS)


def find_node() -> str:
    """The Node 22 binary (the native gl/canvas modules are built for Node 22): TEXTCRAFT_NODE, Homebrew's
    node@22, an nvm-installed v22, else whatever `node` is on PATH."""
    if os.environ.get("TEXTCRAFT_NODE"):
        return os.environ["TEXTCRAFT_NODE"]
    brew = "/opt/homebrew/opt/node@22/bin/node"
    if os.path.exists(brew):
        return brew
    nvm = (Path.home() / ".nvm" / "versions" / "node").glob("v22.*/bin/node")
    nvm = sorted(nvm, key=lambda p: [int(n) for n in re.findall(r"\d+", p.parent.parent.name)])  # v22.9 < v22.19
    return str(nvm[-1]) if nvm else "node"


def render_sheet(build: dict, keep: Path | None = None, timeout: float = BUILD_TIMEOUT) -> bytes:
    """Render one build and return its 5-view sheet (4 corner views + top-down) as PNG bytes.

    With `keep`, the sheet is also saved to that path. Raises RuntimeError, with the renderer's reason, when the
    build cannot be rendered (empty, malformed, the renderer timed out or is not installed)."""
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "build.json"
        src.write_text(json.dumps(build))
        errors: dict[str, str] = {}
        with _slots:
            render_builds([src], Path(tmp) / "out", errors=errors, timeout=timeout, quiet=True)
        sheet = Path(tmp) / "out" / "build.png"
        data = sheet.read_bytes() if sheet.exists() else b""
        if errors or not data.startswith(PNG):
            why = errors.get("build") or "it wrote no image"
            raise RuntimeError(f"the renderer failed: {why} (render/viewer needs Node 22 and `npm install`)")
    if keep is not None:
        keep = Path(keep)
        keep.parent.mkdir(parents=True, exist_ok=True)
        part = keep.with_name(f"{keep.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        part.write_bytes(data)
        part.replace(keep)  # never leave a half-written image under the final name
    return data


def render_builds(paths, out_dir, chunk: int = 50, node: str | None = None, workers: int = 1,
                  errors: dict | None = None, timeout: float = BUILD_TIMEOUT, quiet: bool = False) -> list[str]:
    """Render builds; `workers` node processes run in parallel, each on its own chunk.

    Returns the names of the builds that failed; with `errors`, their reasons are stored in it by name. A node
    process gets `timeout` seconds per build it was given and is killed (its unrendered builds fail) after that."""
    from concurrent.futures import ThreadPoolExecutor

    node = node or find_node()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [str(Path(p).resolve()) for p in paths if not (out_dir / f"{Path(p).stem}.png").exists()]
    chunks = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    done = [0]
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))

    def run(batch: list[str]) -> list[str]:
        cmd = [node, "render.js", "--out", str(out_dir), "--skip-existing", *batch]
        try:
            p = subprocess.run(cmd, cwd=VIEWER, capture_output=True, text=True, timeout=timeout * len(batch))
            code, out, err = p.returncode, p.stdout, p.stderr
            fatal = [line[6:] for line in err.splitlines() if line.startswith("FATAL ")]
            crash = fatal[-1] if fatal else (err or out).strip()[-300:] or f"node exited with code {code}"
        except subprocess.TimeoutExpired as e:  # subprocess.run has killed the process
            text = [t.decode(errors="replace") if isinstance(t, bytes) else (t or "") for t in (e.stdout, e.stderr)]
            code, out, err = None, text[0], text[1]
            crash = f"timed out after {timeout * len(batch):.0f} s"
        except OSError as e:  # node itself is missing
            code, out, err, crash = None, "", "", f"cannot run {node}: {e}"
        why = {}
        for line in err.splitlines():
            m = re.match(r"FAILED (.+?): (.*)", line)
            if m:
                why[m.group(1)] = m.group(2)
            elif line.startswith("WARN "):
                print(f"  render: {line[5:]}", file=sys.stderr, flush=True)
        if code not in (0, 2):  # the whole process died: every build it left unrendered failed, keep going
            say(f"  renderer crashed: {crash}")
            for b in batch:
                if not (out_dir / f"{Path(b).stem}.png").exists():
                    why.setdefault(Path(b).stem, f"renderer crashed: {crash}")
        if errors is not None:
            errors.update(why)
        done[0] += len(batch)
        say(f"  rendered {done[0]}/{len(todo)}")
        return list(why)

    with ThreadPoolExecutor(max(1, workers)) as ex:
        return [name for bad in ex.map(run, chunks) for name in bad]
