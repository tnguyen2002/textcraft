"""Build DSL + sandboxed executor. Programs -> build JSON ({"palette": [...], "blocks": [[x, y, z, i], ...]})."""

from .executor import execute, execute_many

__all__ = ["execute", "execute_many"]
