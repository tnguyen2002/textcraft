"""Cheap programmatic build filters (PLAN.md §7), applied before the judge."""

from .checks import check_build

__all__ = ["check_build"]
