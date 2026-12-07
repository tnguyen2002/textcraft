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


# --- mix v2: the distillation set -------------------------------------------------------------------------
# Six kinds of request. "structure" is the old taxonomy above (drawn from the existing pool); the other five
# are written fresh. Counts are per size and add up to 10,000: small 1,000 / medium 2,000 / large 4,500 /
# xlarge 2,500.
SIZES_V2: dict[str, int] = {**SIZES, "xlarge": 128}

MIX_V2: dict[str, dict[str, int]] = {
    "structure": {"small": 600, "medium": 1000, "large": 900},
    "scene": {"large": 2000, "xlarge": 1500},
    "creature": {"small": 100, "medium": 400, "large": 400, "xlarge": 100},
    "terrain": {"large": 500, "xlarge": 500},
    "redstone": {"small": 200, "medium": 400, "large": 300, "xlarge": 100},
    "player": {"small": 100, "medium": 200, "large": 400, "xlarge": 300},
}

# overall target 30% terse / 30% short / 25% detailed / 15% constrained; player requests are all terse or
# short, so the other kinds carry slightly less terse
PHRASING_V2 = {"terse": 0.256, "short": 0.30, "detailed": 0.278, "constrained": 0.166}
PHRASING_BY_KIND = {"player": {"terse": 0.7, "short": 0.3}}

# what the prompt writer is told about each kind
KIND_BRIEFS: dict[str, str] = {
    "scene": "a scene, not a lone building: a subject, in a setting, caught at a moment (something is happening "
             "or has just happened). Use the subject, setting and moment hints, or close variants that fit together "
             "better. The scene should read from a distance as one composition.",
    "creature": "a creature or a statue as the whole build: an animal, a mythical beast, a monster, a person or a "
                "monument, with a clear pose and, where it helps, materials or colours. It may sit on a plinth or a "
                "bit of ground, but the figure is the point.",
    "terrain": "a build led by its landform: the terrain (the first hint) is most of the build, and what is built "
               "on or in it (the second hint) is shaped by it.",
    "redstone": "a build with a working mechanism the player operates, in a fitting casing. Say what the player does "
                "(flip a lever, press a button, step on a plate) and what then happens. Only mechanisms that work with "
                "levers, buttons, pressure plates, redstone dust, repeaters, torches, lamps, pistons and sticky pistons, "
                "doors, trapdoors, fence gates, dispensers, droppers, hoppers, note blocks and observers. Nothing that "
                "needs commands, minecarts in motion, mobs or timing a player could not check by trying it once.",
    "player": "what a player types into chat when they just want the thing: a well-known kind of build, a real-world "
              "landmark, a myth or legend, or a base or room players commonly make. Casual wording, usually lower "
              "case, no material lists. Real places and public-domain myths only: no names from games, films, books "
              "or other franchises.",
}

SCENE_SUBJECTS = [
    "dragon", "kraken", "three-masted galleon", "airship", "wizard's tower", "castle", "lighthouse", "stone giant",
    "viking longship", "windmill", "walled village", "merchant caravan", "steam locomotive", "giant tree", "temple",
    "colossal statue", "whale", "pirate camp", "market square", "stone bridge", "fortress gate", "observatory",
    "mining camp", "harbour", "monastery", "giant mushroom grove", "walking machine", "rocket", "submarine",
    "hot air balloons", "giant skeleton", "sphinx", "treehouse village", "travelling circus", "graveyard",
    "farmstead", "fishing village", "clock tower", "siege engines", "ice palace", "crystal cave", "sea serpent",
    "golem", "watchtower", "cathedral", "aqueduct", "shipyard", "lumber mill", "nomad tents", "war elephant",
    "giant sword", "fallen star", "great bell", "library", "tavern", "pagoda", "ziggurat", "amphitheatre",
    "dam", "cable car", "greenhouse", "giant spider", "phoenix", "griffin", "troll", "sunken city", "oasis town",
    "frontier fort", "river barge", "portal gate", "throne hall", "beacon tower", "stone circle", "mammoth",
]
SCENE_SETTINGS = [
    "on a sea stack", "in a jungle clearing", "among desert dunes", "on a frozen lake", "in a swamp",
    "at a cliff edge", "on a floating island", "on a volcanic slope", "in a canyon", "in a river delta",
    "in a mountain pass", "on a coral reef under water", "in a flower meadow", "in a cherry blossom grove",
    "in a giant mushroom forest", "on a badlands mesa", "in snowy taiga", "in a sheltered bay", "at a cave mouth",
    "in a crater", "among flooded ruins", "in a bamboo forest", "on a scorched wasteland", "on a savanna",
    "on a glacier", "beside a waterfall", "on a tidal flat", "in a deep forest", "on terraced hills",
    "at a river crossing", "on a lonely island", "in a salt flat", "in a mangrove", "on a high plateau",
    "inside a huge cavern", "on a windswept moor",
]
SCENE_MOMENTS = [
    "under siege", "half collapsed", "overgrown and reclaimed by nature", "on fire", "struck by lightning",
    "sinking", "crashed", "still under construction, in scaffolding", "decorated for a festival", "long abandoned",
    "flooded", "split in two", "attacked by a huge creature", "at harvest time", "at the moment of launch",
    "during an eruption", "half buried in sand or snow", "in the middle of a duel", "guarded and waiting",
    "wrecked on the rocks", "tangled in giant vines", "on market day", "battered by a storm", "frozen solid",
    "being dug out of the ground", "being towed or hauled", "petrified to stone", "lit up at night",
    "caught mid-fall", "just after a battle", "being repaired", "grown over with crystals", "at low tide",
    "at the moment of discovery", "being loaded for a voyage", "hatching",
]
CREATURES = [
    "dragon", "phoenix", "sea serpent", "griffin", "lion", "wolf", "bear", "eagle", "owl", "fox", "stag", "horse",
    "elephant", "whale", "shark", "octopus", "giant squid", "turtle", "crab", "frog", "snake", "scorpion", "spider",
    "beetle", "butterfly", "bee", "koi fish", "peacock", "swan", "crow", "bat", "cat", "dog", "rabbit", "tiger",
    "panda", "gorilla", "crocodile", "dinosaur", "mammoth", "unicorn", "pegasus", "hydra", "minotaur", "cyclops",
    "golem", "robot", "knight", "samurai", "wizard", "angel", "gargoyle", "mermaid", "centaur", "skeleton",
    "giant hand", "giant skull", "sphinx", "kirin", "thunderbird", "yeti", "troll", "dwarf king", "goddess",
    "fisherman", "blacksmith", "archer", "jellyfish", "seahorse", "snail", "axolotl", "llama", "penguin", "walrus",
]
CREATURE_FORMS = [
    "a statue on a plinth", "a colossal monument", "a living creature caught in motion", "a weathered, mossy statue",
    "a fountain figure", "a guardian pair flanking a stair", "a creature coiled around something",
    "a head and shoulders bust", "a skeleton of the creature", "a creature rearing up", "a sleeping creature",
    "a creature rising out of water", "a creature in flight on a slim support", "a topiary or hedge figure",
    "a creature made of a single striking material", "a creature carved into a rock face",
]
LANDFORMS = [
    "mountain peak", "volcano", "canyon", "sea cliff", "floating island", "waterfall and plunge pool", "river gorge",
    "sea stack", "glacier", "cave system open to the sky", "mesa", "crater lake", "terraced hillside", "atoll",
    "sinkhole", "natural stone arch", "fjord", "sand dune sea", "coral reef", "hot springs terraces", "iceberg",
    "swamp with giant roots", "rocky island", "ravine", "spire forest of stone pillars", "lava field", "hill fort mound",
    "river island", "cliff-ringed cove", "mountain lake", "giant tree stump", "geode cut open", "salt pillars",
    "stepped waterfall cascade", "bowl valley", "pair of peaks joined by a ridge",
]
LANDFORM_BUILDS = [
    "a monastery", "a dwarven forge", "cliff dwellings", "a rope bridge", "a hidden shrine", "a watchtower",
    "a winding path with shrines", "a mine entrance with rails", "a village", "a temple at the summit", "a lighthouse",
    "a hermit's hut", "a castle", "terraced farms", "a smugglers' dock", "stairs cut into the rock", "an observatory",
    "a dragon's lair", "ruins", "a windmill", "a bathhouse", "a fishing camp", "an ice fishing village",
    "a dam and sluice", "a pirate hideout", "a wizard's tower", "a lift and pulley platform", "tombs cut into the rock",
    "a beacon fire", "nothing built at all, only the wild landform", "a ring of standing stones", "a hanging garden",
]
MECHANISMS = [
    "2x2 piston door worked by a lever", "hidden piston door behind a bookshelf or painting, worked by a button",
    "row of redstone lamps switched by one lever", "lamps that light when you step on a pressure plate",
    "drawbridge that pistons retract", "portcullis or gate that pistons raise", "hidden staircase that pistons reveal",
    "trapdoor pitfall trap under a pressure plate", "dispenser arrow trap on a tripwire-free pressure plate",
    "secret room behind a piston wall", "vault door with a lever inside", "lighthouse lamp switched from the door",
    "doorbell: a button that rings note blocks", "note block chime played by a row of buttons",
    "piston table or bed that rises from the floor", "retracting bridge over lava or water",
    "automatic double doors on pressure plates", "fence gates that open together from one lever",
    "dispenser fountain or water gate worked by a lever", "runway or path lights that turn on in sequence with repeaters",
    "blinking beacon using a repeater clock", "combination of two levers that must both be on to open a door",
    "hidden chest room under a piston floor", "stage curtain that pistons draw back", "castle gate with an inside lever",
    "dropper item chute between floors worked by a button", "observer that lights a lamp when a block changes",
    "skylight of trapdoors opened by a lever", "hopper collection line into chests under a shop counter",
    "piston crusher wall trap in a temple corridor", "scoreboard of lamps switched by a bank of levers",
    "torch-inverted night light: lamps on until the lever is flipped", "garage door of pistons",
    "elevator-style piston platform that lifts one block", "secret fireplace passage",
    "window shutters of trapdoors on one lever", "alarm: pressure plate that rings a bell of note blocks and lights lamps",
]
MECHANISM_CASINGS = [
    "cottage", "castle gatehouse", "wizard's tower", "temple", "vault", "lighthouse", "mine entrance", "tavern",
    "library", "dungeon corridor", "treehouse", "modern house", "workshop", "theatre", "shop", "barn", "fortress wall",
    "underground base", "train station", "harbour warehouse", "greenhouse", "town square", "bridge", "pyramid",
    "manor house", "observatory", "bank", "ship", "street", "garden",
]
PLAYER_SUBJECTS = [
    "pirate ship", "medieval castle", "eiffel tower", "taj mahal", "colosseum", "big ben", "golden gate bridge",
    "great wall of china", "stonehenge", "parthenon", "statue of liberty", "pyramids of giza", "fairytale castle",
    "st basil's cathedral", "sydney opera house", "leaning tower of pisa", "angkor wat", "machu picchu", "petra",
    "mount rushmore", "tower bridge", "skyscraper", "space shuttle", "ocean liner", "viking longship", "noah's ark",
    "trojan horse", "mount olympus", "atlantis", "hanging gardens of babylon", "lighthouse of alexandria",
    "colossus of rhodes", "japanese castle", "mayan pyramid", "easter island heads", "white house", "notre dame",
    "hagia sophia", "forbidden city", "dutch windmill", "roman aqueduct", "football stadium", "rollercoaster",
    "ferris wheel", "aircraft carrier", "steam train", "ufo", "giant robot", "giant rubber duck", "volcano base",
    "treehouse", "hobbit hole", "city block", "dream house", "mega base", "survival starter base", "nether portal room",
    "spawn hub", "storage room", "enchanting room", "underwater base", "sky island base", "mob-proof village wall",
    "wizard tower", "dragon", "haunted mansion", "ancient egyptian city", "greek temple", "roman forum",
    "chinese pagoda", "arc de triomphe", "brandenburg gate", "neuschwanstein", "alhambra", "tower of babel",
    "labyrinth with a minotaur", "camelot", "el dorado", "valhalla", "yggdrasil", "garden of eden", "sphinx",
    "medieval town", "wild west town", "space station", "lighthouse", "igloo village", "farm", "zoo", "theme park",
    "airport", "harbour", "cathedral", "mosque", "cruise ship", "battleship", "hot air balloon", "blimp", "rocket",
    "fountain", "statue of a knight", "giant tree", "mushroom house", "beach house", "modern mansion", "log cabin",
    "japanese garden", "bamboo temple", "desert temple", "jungle temple", "ice castle", "sand castle", "clock tower",
]


@dataclass(frozen=True)
class SpecV2:
    kind: str
    hints: str  # shown to the prompt writer, e.g. "subject=kraken; setting=in a swamp; moment=sinking"
    style: str
    size: str
    max_edge: int
    phrasing: str

    def to_dict(self) -> dict:
        d = asdict(self)
        # `category` and `subject_hint` keep the records usable by everything written for the old taxonomy
        return {**d, "category": self.kind, "subject_hint": self.hints}


def _hints(kind: str, rng: random.Random) -> str:
    if kind == "scene":
        return (f"subject={rng.choice(SCENE_SUBJECTS)}; setting={rng.choice(SCENE_SETTINGS)}; "
                f"moment={rng.choice(SCENE_MOMENTS)}")
    if kind == "creature":
        return f"creature={rng.choice(CREATURES)}; form={rng.choice(CREATURE_FORMS)}"
    if kind == "terrain":
        return f"landform={rng.choice(LANDFORMS)}; built on or in it={rng.choice(LANDFORM_BUILDS)}"
    if kind == "redstone":
        return f"mechanism={rng.choice(MECHANISMS)}; casing={rng.choice(MECHANISM_CASINGS)}"
    if kind == "player":
        return f"subject={rng.choice(PLAYER_SUBJECTS)}"
    raise ValueError(kind)


def sample_spec_v2(kind: str, size: str, rng: random.Random) -> SpecV2:
    # most player requests name no style; elsewhere a style is given about as often as in the old set
    style = "none" if kind == "player" or rng.random() < 0.35 else rng.choice(STYLES)
    return SpecV2(kind=kind, hints=_hints(kind, rng), style=style, size=size, max_edge=SIZES_V2[size],
                  phrasing=_weighted(rng, PHRASING_BY_KIND.get(kind, PHRASING_V2)))


def sample_specs_v2(rng: random.Random, extra: float = 0.0) -> list[SpecV2]:
    """One spec per new prompt in MIX_V2 (every kind but "structure"), with `extra` (e.g. 0.15) more of each
    cell to cover dedup losses and an eval split. Shuffled, so each API call sees a mix of kinds."""
    specs = [sample_spec_v2(kind, size, rng)
             for kind, sizes in MIX_V2.items() if kind != "structure"
             for size, n in sizes.items() for _ in range(round(n * (1 + extra)))]
    rng.shuffle(specs)
    return specs
