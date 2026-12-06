"""Subprocess entry point: read {"source", "size", "seed", "time_limit", "api"} JSON on stdin, write result JSON.

Invoked by dsl.executor; not meant to be run by hand.
"""

from __future__ import annotations

import json
import resource
import signal
import sys


class _Timeout(BaseException):  # BaseException so program code can't swallow it
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def main() -> None:
    req = json.loads(sys.stdin.read())
    time_limit = float(req.get("time_limit", 2.0))
    # CPU backstop (seconds) and memory cap. RLIMIT_AS is enforced on Linux; macOS ignores it.
    cpu = int(time_limit) + 3
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    try:
        mem = int(req.get("max_mem_mb", 2048)) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except (ValueError, OSError):
        pass
    sys.setrecursionlimit(500)

    from dsl.sandbox import run_program  # import after limits; numpy import happens here

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, time_limit)
    try:
        result = run_program(req["source"], size=int(req.get("size", 64)), seed=int(req.get("seed", 0)),
                             api=req.get("api", "dsl"))
    except _Timeout:
        result = {"ok": False, "error": {"type": "Timeout", "message": f"exceeded {time_limit}s", "line": None},
                  "build": None, "stats": {}}
    except MemoryError:
        result = {"ok": False, "error": {"type": "MemoryError", "message": "out of memory", "line": None},
                  "build": None, "stats": {}}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    main()
