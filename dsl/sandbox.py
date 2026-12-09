"""AST-whitelisted, restricted-builtins execution of a DSL program (in the current process).

Don't call run_program() on untrusted code in your main process: use dsl.executor.execute(), which runs
it in a subprocess (dsl/worker.py) with a wall-clock limit and resource limits. This module checks the
AST, runs the program against a Grid, and reports errors with line numbers.

Allowed: plain Python expressions and statements (assignments, if/for/while, def, lambda, comprehensions,
f-strings), a fixed set of builtins, `math`, a seeded `random`, and the two building functions
(safeSetBlock, safeFill).
`import math` / `import random` (and `from math import sin`, `import random as r`, ...) are accepted and
rewritten to bind the safe versions; any other import is rejected.
Not allowed: class, try/with, global/nonlocal, del, yield/async, names starting with "__", and any
attribute that starts with "_" (blocks introspection escapes such as ().__class__), plus
str.format/format_map.
"""

from __future__ import annotations

import ast
import math
import sys
import random as _random
import time
import traceback
from types import SimpleNamespace

from . import blocks as B
from .api import DSLError, DSLLimit, Grid

MAX_SOURCE_CHARS = 40_000  # room for a 12,288-token reply (mc.server --max-tokens)

_ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.While, ast.If, ast.Break,
    ast.Continue, ast.Pass, ast.FunctionDef, ast.Return, ast.Lambda, ast.arguments, ast.arg, ast.keyword,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.Call, ast.Name, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.IfExp, ast.Attribute, ast.Starred, ast.JoinedStr, ast.FormattedValue,
    ast.NamedExpr, ast.Assert, ast.Load, ast.Store, ast.Del,
    ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context,
)
_DENIED_ATTRS = {"format", "format_map", "mro", "gi_frame", "f_globals", "f_locals", "f_builtins"}


class ProgramError(Exception):
    def __init__(self, kind: str, message: str, line: int | None = None) -> None:
        super().__init__(message)
        self.kind, self.message, self.line = kind, message, line

    def as_dict(self) -> dict:
        return {"type": self.kind, "message": self.message, "line": self.line}


_ALLOWED_MODULES = {"math", "random"}


class _RewriteImports(ast.NodeTransformer):
    """`import math as m` -> `m = math`; `from random import choice as c` -> `c = random.choice`."""

    def _assign(self, node, target: str, value: ast.expr) -> ast.Assign:
        return ast.copy_location(ast.Assign(targets=[ast.Name(target, ast.Store())], value=value), node)

    def visit_Import(self, node: ast.Import):
        out = []
        for a in node.names:
            if a.name not in _ALLOWED_MODULES:
                raise ProgramError("Forbidden", f"import {a.name} is not allowed (only math and random)", node.lineno)
            out.append(self._assign(node, a.asname or a.name, ast.Name(a.name, ast.Load())))
        return out

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module not in _ALLOWED_MODULES or node.level:
            raise ProgramError("Forbidden", f"import from {node.module} is not allowed (only math and random)",
                               node.lineno)
        out = []
        for a in node.names:
            if a.name == "*":
                raise ProgramError("Forbidden", f"use 'import {node.module}' instead of 'from {node.module} import *'",
                                   node.lineno)
            out.append(self._assign(node, a.asname or a.name,
                                    ast.Attribute(ast.Name(node.module, ast.Load()), a.name, ast.Load())))
        return out


def check_ast(source: str) -> ast.Module:
    if len(source) > MAX_SOURCE_CHARS:
        raise ProgramError("TooLong", f"program longer than {MAX_SOURCE_CHARS} characters")
    try:
        tree = ast.parse(source, filename="<program>")
    except SyntaxError as e:
        raise ProgramError("SyntaxError", e.msg, e.lineno) from None
    tree = ast.fix_missing_locations(_RewriteImports().visit(tree))
    for node in ast.walk(tree):
        line = getattr(node, "lineno", None)
        if not isinstance(node, _ALLOWED_NODES):
            raise ProgramError("Forbidden", f"{type(node).__name__} is not allowed", line)
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ProgramError("Forbidden", f"names starting with '__' are not allowed ({node.id})", line)
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _DENIED_ATTRS):
            raise ProgramError("Forbidden", f"attribute .{node.attr} is not allowed", line)
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise ProgramError("Forbidden", "decorators are not allowed", line)
        if isinstance(node, ast.arg) and node.arg.startswith("__"):
            raise ProgramError("Forbidden", "argument names starting with '__' are not allowed", line)
    return tree


_SAFE_BUILTINS = {
    n: getattr(__builtins__, n) if not isinstance(__builtins__, dict) else __builtins__[n]
    for n in ("abs all any bool callable dict divmod enumerate filter float hasattr hash int isinstance len list "
              "map max min "
              "pow range reversed round set sorted str sum tuple zip ValueError").split()
}
_MATH = SimpleNamespace(**{n: getattr(math, n) for n in (
    "pi tau e inf sin cos tan asin acos atan atan2 sqrt hypot floor ceil trunc fabs exp log log2 log10 "
    "radians degrees copysign isclose dist prod comb gcd").split()})


class _Random:
    """Seeded random with only value-producing methods (deterministic per program)."""

    def __init__(self, seed: int) -> None:
        r = _random.Random(seed)
        self.random, self.randint, self.uniform = r.random, r.randint, r.uniform
        self.choice, self.choices, self.shuffle, self.sample = r.choice, r.choices, r.shuffle, r.sample
        self.randrange, self.gauss, self.seed = r.randrange, r.gauss, r.seed

    def __call__(self) -> float:  # random() as shorthand for random.random()
        return self.random()


MAX_WARNINGS = 50  # kept in the result; the total is in stats["warnings"]


def namespace(grid: Grid, seed: int = 0, warnings: list | None = None) -> dict:
    """The names a program sees: safe builtins, math, random, SIZE and the two building functions.

    A building call with an invalid block, block state or option does not stop the program: the call is
    skipped and {"line", "message"} is appended to `warnings` (with a "count" for repeats of the same line
    and message). Only a resource limit (DSLLimit) still raises."""
    warnings = [] if warnings is None else warnings
    seen: dict[tuple, dict] = {}

    def guarded(fn):
        def call(*args):
            try:
                fn(*args)
            except DSLLimit:
                raise
            except (DSLError, B.BlockError) as e:
                frame = sys._getframe(2)  # call <- the lambda in the namespace <- the program
                line = frame.f_lineno if frame.f_code.co_filename == "<program>" else None
                key = (line, str(e))
                if key in seen:
                    seen[key]["count"] += 1
                else:
                    seen[key] = {"line": line, "message": str(e), "count": 1}
                    warnings.append(seen[key])
        return call

    set_block, fill, frame = guarded(grid.safeSetBlock), guarded(grid.safeFill), guarded(grid.frame)
    summon = guarded(grid.summon)
    ns = {"__builtins__": dict(_SAFE_BUILTINS)}
    ns["__builtins__"]["print"] = lambda *a, **k: None
    rnd = _Random(seed)
    ns.update(
        math=_MATH, random=rnd, SIZE=grid.size,
        choice=rnd.choice, randint=rnd.randint, uniform=rnd.uniform,  # common bare uses
        safeSetBlock=lambda x, y, z, blockType, options=None: set_block(x, y, z, blockType, options),
        safeFill=lambda x1, y1, z1, x2, y2, z2, blockType, options=None:
            fill(x1, y1, z1, x2, y2, z2, blockType, options),
        frame=lambda ticks=10: frame(ticks),  # animation (documented only for animated requests)
        # entities (documented only when the request text carries dsl/spec_entities.md)
        summon=lambda x, y, z, entityType, options=None: summon(x, y, z, entityType, options),
    )
    return ns


def _user_line(tb) -> int | None:
    line = None
    for frame in traceback.extract_tb(tb):
        if frame.filename == "<program>":
            line = frame.lineno
    return line


def run_program(source: str, size: int = 64, seed: int = 0, max_writes: int = 20_000_000) -> dict:
    """Execute a program in-process. Returns {"ok", "error", "build", "stats", "warnings"}.

    "warnings" lists the building calls that were skipped (invalid block, state or option), at most
    MAX_WARNINGS distinct ones; stats["warnings"] counts every skipped call."""
    t0 = time.perf_counter()
    grid = Grid(size=size, max_writes=max_writes)
    warnings: list[dict] = []
    try:
        tree = check_ast(source)
        code = compile(tree, "<program>", "exec")
        try:
            exec(code, namespace(grid, seed, warnings))
        except (DSLError, B.BlockError) as e:
            raise ProgramError("DSLError", str(e), _user_line(e.__traceback__)) from None
        except RecursionError as e:
            raise ProgramError("RecursionError", "maximum recursion depth exceeded", _user_line(e.__traceback__)) from None
        except Exception as e:  # noqa: BLE001 - any program error invalidates the sample
            raise ProgramError(type(e).__name__, str(e), _user_line(e.__traceback__)) from None
        grid.close_frames()
        try:
            grid.finalize()
            animation = grid.animation()
        except (DSLError, B.BlockError) as e:
            raise ProgramError("DSLError", str(e)) from None
        except Exception as e:  # noqa: BLE001 - executor bug, not the program's fault; report it distinctly
            raise ProgramError("InternalError", f"{type(e).__name__}: {e}") from None
    except ProgramError as e:
        return {"ok": False, "error": e.as_dict(), "build": None, "warnings": warnings[:MAX_WARNINGS],
                "stats": {"exec_ms": round((time.perf_counter() - t0) * 1000, 1)}}
    build = grid.to_build()
    stats = {
        "blocks": len(build["blocks"]),
        "palette_size": len(build["palette"]),
        "clipped": grid.clipped,
        "ops": grid.ops,
        "writes": grid.writes,
        "warnings": sum(w["count"] for w in warnings),
        "exec_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    if build["blocks"]:
        import numpy as np

        p = np.asarray(build["blocks"])[:, :3]
        stats["bbox"] = {"min": p.min(0).tolist(), "max": p.max(0).tolist(),
                         "size": (p.max(0) - p.min(0) + 1).tolist()}
    out = {"ok": True, "error": None, "build": build, "stats": stats, "warnings": warnings[:MAX_WARNINGS]}
    if grid.entities:
        out["entities"] = grid.entities
        stats["entities"] = len(grid.entities)
    if animation:
        out["animation"] = animation
        stats["frames"] = len(animation["frames"])
        stats["animated_blocks"] = len(animation["frames"][0])
    return out
