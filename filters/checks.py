"""Programmatic sanity filters for executed builds (PLAN.md §7).

check_build(build, max_edge, clipped) -> {"pass": bool, "reasons": [...], "metrics": {...}}

Checks:
- block count within bounds for the size class
- bounding box fits the prompt's max edge (with slack)
- floating junk: blocks in small (< 8 blocks) ungrounded clumps, using 26-connectivity
- hovering parts: blocks not connected to the ground even when one-block gaps are bridged. A strict
  6-connected floating fraction misfires on good builds: pagoda tiers rest on hidden roof interiors
  and leaf canopies touch branches diagonally. Thresholds were tuned on an early 98-build trial: good
  builds had <= 1.2% junk and ~0% hovering; the damaged test cottage has 4.8% junk. Re-check them on
  the DeepSeek teacher builds.
- not a solid blob: blocks / bbox volume
- at least 2 distinct block types (ignoring block states)
- little clipping against the grid boundary
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

MIN_BLOCKS = {16: 20, 32: 60, 64: 150, 128: 400}
EDGE_SLACK = 1.25  # allow builds up to 25% (+2 blocks) past the requested max edge
MAX_JUNK = 0.025
JUNK_CLUMP = 8  # ungrounded clumps smaller than this count as junk
MAX_HOVER = 0.05
MAX_FILL = 0.70
MIN_FILL_CHECK_VOLUME = 125  # tiny objects may legitimately be dense
MAX_CLIPPED_FRAC = 0.10

_S26 = ndimage.generate_binary_structure(3, 3)


def _ungrounded(labels: np.ndarray, occupied: np.ndarray, rel: np.ndarray) -> np.ndarray:
    """Per-block mask: True if the block's component has no block in the ground layer (index 1, padded)."""
    grounded = np.unique(labels[:, 1, :][occupied[:, 1, :]])
    return ~np.isin(labels[rel[:, 0], rel[:, 1], rel[:, 2]], grounded[grounded > 0])


def check_build(build: dict, max_edge: int, clipped: int = 0) -> dict:
    blocks = np.asarray(build["blocks"], dtype=np.int64).reshape(-1, 4)
    n = len(blocks)
    reasons: list[str] = []
    metrics: dict = {"blocks": n}
    if n == 0:
        return {"pass": False, "reasons": ["empty"], "metrics": metrics}

    pos = blocks[:, :3]
    lo, hi = pos.min(0), pos.max(0)
    size = hi - lo + 1
    metrics["bbox"] = size.tolist()

    min_blocks = MIN_BLOCKS.get(max_edge, 20)
    if n < min_blocks:
        reasons.append(f"too few blocks ({n} < {min_blocks})")
    limit = int(max_edge * EDGE_SLACK) + 2
    if size.max() > limit:
        reasons.append(f"bbox {size.tolist()} exceeds max edge {max_edge} (limit {limit})")

    # floating junk / hovering parts (grid padded by 1 so dilation doesn't wrap at the edges)
    grid = np.zeros(tuple(size + 2), dtype=bool)
    rel = pos - lo + 1
    grid[rel[:, 0], rel[:, 1], rel[:, 2]] = True
    if lo[1] != 0:
        reasons.append(f"nothing touches the ground (lowest y = {int(lo[1])})")
        junk = hover = 1.0
    else:
        labels, _ = ndimage.label(grid, structure=_S26)
        sizes = np.bincount(labels.ravel())
        block_labels = labels[rel[:, 0], rel[:, 1], rel[:, 2]]
        junk = float(np.mean(_ungrounded(labels, grid, rel) & (sizes[block_labels] < JUNK_CLUMP)))
        bridged, _ = ndimage.label(ndimage.binary_dilation(grid, _S26), structure=_S26)
        hover = float(np.mean(_ungrounded(bridged, grid, rel)))
        if junk > MAX_JUNK:
            reasons.append(f"floating junk {junk:.1%} > {MAX_JUNK:.1%}")
        if hover > MAX_HOVER:
            reasons.append(f"hovering parts {hover:.1%} > {MAX_HOVER:.0%}")
    metrics["junk_frac"] = round(junk, 4)
    metrics["hover_frac"] = round(hover, 4)

    vol = int(np.prod(size))
    fill = n / vol
    metrics["fill_frac"] = round(fill, 4)
    if vol >= MIN_FILL_CHECK_VOLUME and fill > MAX_FILL:
        reasons.append(f"solid blob (fills {fill:.0%} of its bounding box)")

    names = {b.split("[", 1)[0] for b in build["palette"]}
    metrics["block_types"] = len(names)
    if len(names) < 2:
        reasons.append("fewer than 2 block types")

    metrics["clipped"] = clipped
    if clipped > MAX_CLIPPED_FRAC * n:
        reasons.append(f"{clipped} voxels clipped at the grid boundary")

    return {"pass": not reasons, "reasons": reasons, "metrics": metrics}
