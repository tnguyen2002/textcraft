"""Entities a program can place with summon(): armor stands (posed, dressed figures) and still animals/villagers.

validate() turns one summon() call into what the game needs: {"type", "pos": [x, y, z], "yaw", "nbt"}, where pos is
in grid cells (the entity stands at the centre of cell x, z with its feet at height y; fractions shift it), yaw is
Minecraft's (0 = south, 90 = west, 180 = north, -90 = east) and nbt is the SNBT a /summon command would take.
An invalid call raises DSLError, which the sandbox turns into a skipped call with a message for the model.

See dsl/spec_entities.md for the model-facing documentation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import blocks as B

MAX_ENTITIES = 100

ANIMALS = ("cow pig sheep chicken horse donkey mule llama cat wolf fox rabbit parrot bee goat frog turtle panda "
           "polar_bear mooshroom camel ocelot sniffer axolotl cod salmon tropical_fish squid").split()
TYPES = ("armor_stand", "villager", "wandering_trader", "iron_golem", "allay", *ANIMALS)
NO_BABY = {"armor_stand", "wandering_trader", "iron_golem", "allay", "parrot", "frog", "cod", "salmon",
           "tropical_fish", "squid"}

COMPASS = {"south": 0, "southwest": 45, "west": 90, "northwest": 135, "north": 180, "northeast": -135,
           "east": -90, "southeast": -45}
DYES = {"white": 0xF9FFFE, "orange": 0xF9801D, "magenta": 0xC74EBD, "light_blue": 0x3AB3DA, "yellow": 0xFED83D,
        "lime": 0x80C71F, "pink": 0xF38BAA, "gray": 0x474F52, "light_gray": 0x9D9D97, "cyan": 0x169C9C,
        "purple": 0x8932B8, "blue": 0x3C44AA, "brown": 0x835432, "green": 0x5E7C16, "red": 0xB02E26,
        "black": 0x1D1D21}
PROFESSIONS = ("none armorer butcher cartographer cleric farmer fisherman fletcher leatherworker librarian mason "
               "nitwit shepherd toolsmith weaponsmith").split()
BIOMES = "plains desert jungle savanna snow swamp taiga".split()
ARMOR = ("feet", "legs", "chest", "head")  # NBT order
HANDS = ("right", "left")
POSE = {"head": "Head", "body": "Body", "left_arm": "LeftArm", "right_arm": "RightArm", "left_leg": "LeftLeg",
        "right_leg": "RightLeg"}
OPTIONS = ("facing", "name", "armor", "hands", "pose", "small", "invisible", "base", "baby", "profession", "biome",
           "color", "wander")

_ITEMS: set[str] | None = None


def _items() -> set[str]:
    global _ITEMS
    if _ITEMS is None:
        _ITEMS = set(json.loads((Path(__file__).parent / "items_1_20_1.json").read_text())) | set(B.table())
    return _ITEMS


def _num(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise B.BlockError(f"{name} must be a number, got {v!r}")
    return float(v)


def _quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _f(v: float) -> str:
    return f"{round(v, 2):g}f"


def _rgb(c, what: str) -> int:
    if isinstance(c, str) and c in DYES:
        return DYES[c]
    if isinstance(c, str) and len(c) == 7 and c[0] == "#":
        try:
            return int(c[1:], 16)
        except ValueError:
            pass
    if isinstance(c, (list, tuple)) and len(c) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in c):
        return (c[0] << 16) | (c[1] << 8) | c[2]
    raise B.BlockError(f'{what} must be a dye name such as "red", "#rrggbb" or [r, g, b], got {c!r}')


def _item(spec, slot: str) -> str:
    """An item for one slot -> SNBT ("{}" for none). spec: "iron_helmet" or {"id": "leather_boots", "color": "#553311"}."""
    if spec is None:
        return "{}"
    if isinstance(spec, str):
        spec = {"id": spec}
    if not isinstance(spec, dict) or not isinstance(spec.get("id"), str):
        raise B.BlockError(f'{slot} must be an item name or {{"id": name, "color": ...}}, got {spec!r}')
    unknown = [k for k in spec if k not in ("id", "color")]
    if unknown:
        raise B.BlockError(f"unknown item key {unknown[0]!r} (valid: id, color)")
    name = spec["id"].removeprefix("minecraft:")
    if name not in _items():
        raise B.BlockError(f"unknown item {name!r} for {slot}")
    tag = ""
    if spec.get("color") is not None:
        if not name.startswith("leather_"):
            raise B.BlockError(f"only leather armor can be coloured, not {name!r}")
        tag = f",tag:{{display:{{color:{_rgb(spec['color'], 'color')}}}}}"
    return f'{{id:"minecraft:{name}",Count:1b{tag}}}'


def _slots(value, names: tuple[str, ...], what: str) -> str:
    if not isinstance(value, dict):
        raise B.BlockError(f"{what} must be a dict with keys from: {', '.join(names)}")
    unknown = [k for k in value if k not in names]
    if unknown:
        raise B.BlockError(f"unknown {what} slot {unknown[0]!r} (valid: {', '.join(names)})")
    return "[" + ",".join(_item(value.get(n), f"{what} {n}") for n in names) + "]"


def _yaw(facing) -> float:
    if facing is None:
        return 0.0
    if isinstance(facing, str):
        if facing not in COMPASS:
            raise B.BlockError(f"unknown facing {facing!r} (valid: {', '.join(COMPASS)}, or degrees)")
        return float(COMPASS[facing])
    return (_num(facing, "facing") + 180.0) % 360.0 - 180.0


def validate(x, y, z, entity_type, options, size: int) -> dict:
    if not isinstance(entity_type, str):
        raise B.BlockError(f"entityType must be a string, got {type(entity_type).__name__}")
    kind = entity_type.removeprefix("minecraft:")
    if kind not in TYPES:
        raise B.BlockError(f"unknown or unsupported entity {kind!r} (valid: {', '.join(TYPES)})")
    pos = [_num(v, n) for v, n in zip((x, y, z), "xyz")]
    if not all(0 <= v < size for v in pos):
        raise B.BlockError(f"entity position {tuple(round(v, 2) for v in pos)} is outside the grid")
    o = {} if options is None else options
    if not isinstance(o, dict):
        raise B.BlockError('options must be a dict such as {"facing": "south", "armor": {"head": "iron_helmet"}}')
    unknown = [k for k in o if k not in OPTIONS]
    if unknown:
        raise B.BlockError(f"unknown option {unknown[0]!r} (valid: {', '.join(OPTIONS)})")
    stand = kind == "armor_stand"
    for k, ok, who in (("pose", stand, "armor_stand"), ("small", stand, "armor_stand"), ("base", stand, "armor_stand"),
                       ("profession", kind == "villager", "villager"), ("biome", kind == "villager", "villager"),
                       ("color", kind == "sheep", "sheep"), ("wander", not stand, "animals and villagers"),
                       ("baby", kind not in NO_BABY, "animals and villagers")):
        if k in o and not ok:
            raise B.BlockError(f"option {k!r} is only for {who}, not {kind}")
    nbt = []
    if o.get("name") is not None:
        if not isinstance(o["name"], str) or not o["name"].strip() or len(o["name"]) > 40:
            raise B.BlockError("name must be a string of 1 to 40 characters")
        nbt.append(f"CustomName:{_quote(json.dumps({'text': o['name'].strip()}, ensure_ascii=False))}")
    if o.get("armor") is not None:
        nbt.append(f"ArmorItems:{_slots(o['armor'], ARMOR, 'armor')}")
    if o.get("hands") is not None:
        nbt.append(f"HandItems:{_slots(o['hands'], HANDS, 'hands')}")
    if o.get("invisible"):
        nbt.append("Invisible:1b")
    if stand:
        nbt += ["NoGravity:1b", "ShowArms:1b"]  # stays where it is put (a seat, a slab); arms so it reads as a person
        if not o.get("base"):
            nbt.append("NoBasePlate:1b")
        if o.get("small"):
            nbt.append("Small:1b")
        if o.get("pose") is not None:
            pose = o["pose"]
            if not isinstance(pose, dict):
                raise B.BlockError(f"pose must be a dict with keys from: {', '.join(POSE)}")
            parts = []
            for part, angles in pose.items():
                if part not in POSE:
                    raise B.BlockError(f"unknown pose part {part!r} (valid: {', '.join(POSE)})")
                if not isinstance(angles, (list, tuple)) or len(angles) != 3:
                    raise B.BlockError(f"pose {part} must be [x, y, z] in degrees, got {angles!r}")
                parts.append(f"{POSE[part]}:[{','.join(_f(_num(a, f'pose {part}')) for a in angles)}]")
            if parts:
                nbt.append("Pose:{" + ",".join(parts) + "}")
    else:
        nbt.append("PersistenceRequired:1b")
        if not o.get("wander"):
            nbt.append("NoAI:1b")  # stands still where it is put (and does not fall)
        if o.get("baby"):
            nbt.append("Age:-2147483648")
        if kind == "villager":
            prof, biome = o.get("profession") or "none", o.get("biome") or "plains"
            if prof not in PROFESSIONS:
                raise B.BlockError(f"unknown profession {prof!r} (valid: {', '.join(PROFESSIONS)})")
            if biome not in BIOMES:
                raise B.BlockError(f"unknown villager biome {biome!r} (valid: {', '.join(BIOMES)})")
            nbt.append(f'VillagerData:{{profession:"minecraft:{prof}",type:"minecraft:{biome}",level:2}}')
        if o.get("color") is not None:
            if o["color"] not in DYES:
                raise B.BlockError(f"unknown sheep color {o['color']!r} (valid: {', '.join(DYES)})")
            nbt.append(f"Color:{list(DYES).index(o['color'])}b")
    return {"type": kind, "pos": [round(v, 3) for v in pos], "yaw": _yaw(o.get("facing")),
            "nbt": "{" + ",".join(nbt) + "}"}
