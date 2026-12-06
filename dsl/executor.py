"""Run DSL programs safely: one subprocess per program, wall-clock limit, resource limits.

    from dsl import execute, execute_many
    r = execute(source)            # api="mcbench" runs it with safeSetBlock / safeFill only (dsl/mcbench.py)
                                   # {"ok": bool, "error": {...} | None, "build": {...} | None, "stats": {...}}
    rs = execute_many(sources)     # parallel, order preserved
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _fail(kind: str, msg: str) -> dict:
    return {"ok": False, "error": {"type": kind, "message": msg, "line": None}, "build": None, "stats": {}}


def execute(source: str, size: int = 64, seed: int = 0, time_limit: float = 2.0, max_mem_mb: int = 2048,
            api: str = "dsl") -> dict:
    req = json.dumps({"source": source, "size": size, "seed": seed, "time_limit": time_limit,
                      "max_mem_mb": max_mem_mb, "api": api})
    try:
        p = subprocess.run(
            [sys.executable, "-E", "-s", "-m", "dsl.worker"],
            input=req, capture_output=True, text=True, cwd=REPO,
            timeout=time_limit + 10,  # backstop; the worker enforces time_limit itself
            env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
        )
    except subprocess.TimeoutExpired:
        return _fail("Timeout", f"worker exceeded {time_limit + 10}s")
    if p.returncode != 0 or not p.stdout:
        tail = (p.stderr or "").strip().splitlines()[-1:] or [f"exit code {p.returncode}"]
        kind = "Timeout" if p.returncode in (-9, -24, 152) else "Crash"  # SIGKILL / SIGXCPU
        return _fail(kind, tail[0][:300])
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return _fail("Crash", "worker returned invalid JSON")


def execute_many(sources: list[str], workers: int | None = None, **kw) -> list[dict]:
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda s: execute(s, **kw), sources))
