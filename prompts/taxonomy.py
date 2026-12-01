"""Combinatorial taxonomy for build prompts.

Each prompt is generated from a *spec* sampled from these axes, so the dataset
stays diverse and every prompt carries metadata we can slice results by later.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

# category -> example subjects (the LLM may pick these or invent close variants)
CATEGORIES: dict[str, list[str]] = {
    "house": ["cottage", "cabin", "villa", "farmhouse", "treehouse", "hobbit hole", "townhouse", "beach hut"],
    "tower": ["watchtower", "wizard tower", "bell tower", "clock tower", "lighthouse", "water tower"],
    "castle_fort": ["castle", "keep", "fort", "gatehouse", "palisade fort", "citadel"],
    "religious": ["temple", "shrine", "chapel", "cathedral", "pagoda", "monastery"],
    "civic_commercial": ["market stall", "tavern", "blacksmith", "bakery", "library", "town hall", "inn", "bank"],
    "infrastructure": ["bridge", "aqueduct", "dam", "well", "train station", "harbor dock", "windmill", "watermill"],
    "farm_nature": ["barn", "greenhouse", "stable", "beehive farm", "giant tree", "flower garden", "pond with gazebo"],
    "vehicle": ["sailing ship", "pirate ship", "airship", "steam locomotive", "submarine", "hot air balloon", "car"],
    "statue_creature": ["dragon statue", "giant knight statue", "fox statue", "whale", "owl", "robot", "golem"],
    "ruin_landmark": ["ruined temple", "abandoned mineshaft entrance", "stone circle", "pyramid", "obelisk", "colosseum"],
    "scifi_modern": ["space station module", "rocket on launch pad", "modern skyscraper", "glass office", "observatory"],
    "small_object": ["campfire scene", "fountain", "giant mushroom", "lamp post", "throne", "treasure chest pile"],
}

STYLES: list[str] = [
    "medieval", "japanese", "modern", "steampunk", "desert", "nordic", "fantasy", "elven", "dwarven",
    "sci-fi", "rustic", "gothic", "victorian", "mediterranean", "tropical", "aztec", "chinese",
    "post-apocalyptic", "cozy", "spooky", "minimalist", "art deco", "none",  # "none" = no style specified
]

# size tag -> max bounding box edge in blocks (matches the DSL grid caps)
SIZES: dict[str, int] = {"small": 16, "medium": 32, "large": 64}

PHRASINGS: dict[str, str] = {
    "terse": "2-6 words, like a quick search query (e.g. 'red barn').",
    "short": "one natural sentence naming the build and one or two key traits.",
    "detailed": "2-4 sentences describing features, materials and overall look.",
    "constrained": "one or two sentences with concrete, checkable constraints: counts (e.g. 'three towers'), "
    "specific Minecraft block materials, colors, number of floors or approximate dimensions.",
}

# sampling weights so the dataset isn't dominated by any one phrasing / size
PHRASING_WEIGHTS = {"terse": 0.2, "short": 0.3, "detailed": 0.3, "constrained": 0.2}
SIZE_WEIGHTS = {"small": 0.3, "medium": 0.45, "large": 0.25}

# small objects / creatures are rarely 64^3; keep sizes plausible per category
CATEGORY_SIZE_CAPS = {"small_object": "medium"}


@dataclass(frozen=True)
class Spec:
    category: str
    subject_hint: str
    style: str
    size: str
    max_edge: int
    phrasing: str

    def to_dict(self) -> dict:
        return asdict(self)


def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def sample_spec(rng: random.Random) -> Spec:
    category = rng.choice(list(CATEGORIES))
    size = _weighted(rng, SIZE_WEIGHTS)
    cap = CATEGORY_SIZE_CAPS.get(category)
    if cap and SIZES[size] > SIZES[cap]:
        size = cap
    return Spec(
        category=category,
        subject_hint=rng.choice(CATEGORIES[category]),
        style=rng.choice(STYLES),
        size=size,
        max_edge=SIZES[size],
        phrasing=_weighted(rng, PHRASING_WEIGHTS),
    )


def sample_specs(n: int, rng: random.Random) -> list[Spec]:
    return [sample_spec(rng) for _ in range(n)]
