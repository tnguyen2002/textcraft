"""Execute DSL program files, write build JSON, optionally render.

Usage:
    uv run python -m dsl.run prog.py [more.py ...] --out-dir builds/ [--render render/out/dsl]

Rendering calls render/viewer/render.js with $TEXTCRAFT_NODE (default "node"; the renderer's native
modules need Node 22, see README).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .executor import REPO, execute_many


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--render", type=Path, help="render successful builds into this directory")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--time-limit", type=float, default=2.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = execute_many([p.read_text() for p in args.programs], size=args.size, time_limit=args.time_limit)
    ok_paths = []
    for prog, r in zip(args.programs, results):
        if r["ok"]:
            out = args.out_dir / f"{prog.stem}.json"
            out.write_text(json.dumps(r["build"]))
            ok_paths.append(out)
            s = r["stats"]
            print(f"OK   {prog.name}: {s['blocks']} blocks, {s['palette_size']} block types, "
                  f"bbox {s.get('bbox', {}).get('size')}, clipped {s['clipped']}, {s['exec_ms']} ms")
        else:
            e = r["error"]
            where = f" (line {e['line']})" if e.get("line") else ""
            print(f"FAIL {prog.name}: {e['type']}{where}: {e['message']}")
    if args.render and ok_paths:
        args.render.mkdir(parents=True, exist_ok=True)
        node = os.environ.get("TEXTCRAFT_NODE", "node")
        subprocess.run([node, "render.js", "--out", str(args.render.resolve()), *[str(p.resolve()) for p in ok_paths]],
                       cwd=REPO / "render" / "viewer", check=True)
    sys.exit(0 if len(ok_paths) == len(args.programs) else 1)


if __name__ == "__main__":
    main()
