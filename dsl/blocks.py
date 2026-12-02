"""Block-state validation for the build DSL (Minecraft Java 1.20.1).

Block strings look like "oak_stairs[facing=east,half=bottom]". Only the properties the program sets are
kept. Everything else takes the vanilla default at render/export time. Canonical form: no "minecraft:"
prefix, properties sorted by name.

The state table (blocks_1_20_1.json) is exported from minecraft-data by render/viewer/export-blocks.js.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

TABLE_PATH = Path(__file__).with_name("blocks_1_20_1.json")

# Technical / unobtainable / non-building blocks the model may not place.
DENIED = {
    "cave_air", "void_air", "structure_void", "barrier", "light", "command_block", "chain_command_block",
    "repeating_command_block", "structure_block", "jigsaw", "moving_piston", "piston_head", "end_portal",
    "end_gateway", "nether_portal", "bubble_column", "fire", "soul_fire", "frosted_ice", "spawner",
}

# Names from newer Minecraft versions -> their 1.20.1 equivalent.
ALIASES = {"short_grass": "grass"}

_BLOCK_RE = re.compile(r"^(?:minecraft:)?([a-z0-9_]+)(?:\[([^\]]*)\])?$")


class BlockError(ValueError):
    pass


@lru_cache(maxsize=1)
def table() -> dict[str, dict[str, list[str]]]:
    return json.loads(TABLE_PATH.read_text())


def _fmt_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v).lower() if isinstance(v, str) else str(v)


@lru_cache(maxsize=8192)
def _parse(block: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    m = _BLOCK_RE.match(block.strip().replace(" ", ""))
    if not m:
        raise BlockError(f"bad block string {block!r} (expected e.g. 'oak_stairs[facing=east]')")
    name, prop_str = m.group(1), m.group(2)
    props = []
    if prop_str:
        for kv in prop_str.split(","):
            if not kv:
                continue
            if "=" not in kv:
                raise BlockError(f"bad property {kv!r} in {block!r} (expected key=value)")
            k, v = kv.split("=", 1)
            props.append((k, v))
    return name, tuple(props)


def canonical(block: str, **extra) -> str | None:
    """Validate a block string (plus keyword properties) and return its canonical form.

    Returns None for "air" (i.e. remove the block). Raises BlockError with a helpful message otherwise.
    """
    if not isinstance(block, str):
        raise BlockError(f"block must be a string, got {type(block).__name__}")
    name, props = _parse(block)
    name = ALIASES.get(name, name)
    if name == "air":
        return None
    t = table()
    if name not in t or name in DENIED:
        hint = _suggest(name)
        raise BlockError(f"unknown block {name!r}" + (f"; did you mean {hint}?" if hint else ""))
    merged = dict(props)
    for k, v in extra.items():
        if v is not None:
            merged[k] = _fmt_value(v)
    valid = t[name]
    for k, v in merged.items():
        if k not in valid:
            opts = ", ".join(sorted(valid)) or "none"
            raise BlockError(f"{name} has no property {k!r} (valid: {opts})")
        if v not in valid[k]:
            raise BlockError(f"{name}[{k}={v}] is invalid (valid {k}: {', '.join(valid[k])})")
    if not merged:
        return name
    return name + "[" + ",".join(f"{k}={merged[k]}" for k in sorted(merged)) + "]"


def split(block: str) -> tuple[str, dict[str, str]]:
    """Canonical block string -> (name, props). No validation."""
    name, props = _parse(block)
    return name, dict(props)


def join(name: str, props: dict[str, str]) -> str:
    if not props:
        return name
    return name + "[" + ",".join(f"{k}={props[k]}" for k in sorted(props)) + "]"


def _suggest(name: str) -> str | None:
    import difflib

    m = difflib.get_close_matches(name, [n for n in table() if n not in DENIED], n=3, cutoff=0.75)
    return ", ".join(repr(x) for x in m) if m else None


# --- shape heuristics (used for pane/fence/wall auto-connection) -------------------------------------

_NON_FULL_TOKENS = {
    "stairs", "slab", "fence", "gate", "wall", "pane", "bars", "door", "trapdoor", "sign", "banner", "torch",
    "lantern", "button", "plate", "carpet", "sapling", "pot", "rail", "ladder", "vine", "vines", "chain",
    "rod", "candle", "head", "skull", "bed", "campfire", "leaves", "tulip", "orchid", "allium", "bluet",
    "daisy", "cornflower", "valley", "rose", "dandelion", "poppy", "torchflower", "petals", "sunflower",
    "lilac", "peony", "fern", "bush", "seagrass", "grass", "mushroom", "cake", "snow", "scaffolding",
    "cobweb", "lever", "tripwire", "wire", "repeater", "comparator", "hopper", "cauldron", "stand", "table",
    "bell", "grindstone", "stonecutter", "lectern", "anvil", "chest", "pickle", "coral", "fan", "roots",
    "sprouts", "kelp", "dripleaf", "azalea", "lichen", "frogspawn", "egg", "amethyst", "bud", "cluster",
    "pointed", "dripstone", "conduit", "beacon", "hook", "crops", "wheat", "carrots", "potatoes",
    "beetroots", "stem", "cocoa", "nether", "lily", "pad", "water", "lava", "air",
}
_FULL_OVERRIDES = {"nether_bricks", "netherrack", "nether_gold_ore", "nether_quartz_ore", "nether_wart_block",
                   "crafting_table", "fletching_table", "cartography_table", "smithing_table", "amethyst_block",
                   "budding_amethyst", "dripstone_block", "snow_block", "mushroom_stem", "glass", "tinted_glass"}


@lru_cache(maxsize=4096)
def is_full_cube(name: str) -> bool:
    if name in _FULL_OVERRIDES or name.endswith("_block") or name.endswith("_glass"):
        return True
    return not (set(name.split("_")) & _NON_FULL_TOKENS)


def connect_kind(name: str) -> str | None:
    """'pane' (glass panes, iron bars), 'fence', 'wall', or None."""
    if name.endswith("glass_pane") or name == "glass_pane" or name == "iron_bars":
        return "pane"
    if name.endswith("_fence"):
        return "fence"
    if name.endswith("_wall") and "wall_" not in name and "east" in table().get(name, {}):
        return "wall"
    return None


def is_two_tall(name: str) -> bool:
    """Doors and tall plants: one block string covering an upper and a lower half."""
    return table().get(name, {}).get("half") == ["upper", "lower"]
