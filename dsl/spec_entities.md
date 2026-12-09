## People and animals

Besides blocks, this build can have entities in it: posed armor stands as people, and villagers and animals. One
more function places them:

```python
summon(x, y, z, entityType, options=None)
```

- The entity stands in the middle of cell (x, z) with its feet at height y: on a floor whose top block is at
  y = 4, use y = 5. x, y and z may be fractions (y = 5.5 stands on a slab; x = 10.5 is the edge between two cells).
- A figure is about 2 blocks tall and under 1 wide, so the cells it stands in must be empty: do not summon inside
  a wall, and leave 2 blocks of headroom.
- Entities stay exactly where they are put and do not move. They are the same in every animation frame.
- Use them where the request has people or animals in it, or where a few figures make the scene read (a guard at
  a gate, a smith at an anvil, a shopkeeper behind a stall, sheep in a pen). A handful, each placed on purpose and
  doing something, is better than a crowd; at most 100. The build itself is still made of blocks.
- A skipped `summon` call is reported like a skipped block call.

`entityType`: `armor_stand`, `villager`, `wandering_trader`, `iron_golem`, `allay`, and the animals `cow`, `pig`,
`sheep`, `chicken`, `horse`, `donkey`, `mule`, `llama`, `cat`, `wolf`, `fox`, `rabbit`, `parrot`, `bee`, `goat`,
`frog`, `turtle`, `panda`, `polar_bear`, `mooshroom`, `camel`, `ocelot`, `sniffer`, `axolotl`, `cod`, `salmon`,
`tropical_fish`, `squid` (the last five belong in water). No monsters and no other entities.

Options for every entity:
- `"facing"`: which way it looks: `"north"`, `"south"`, `"east"`, `"west"`, `"northeast"` and so on, or degrees
  (0 = south, 90 = west, 180 = north, -90 = east). Default south. Face people toward what they are doing.
- `"name"`: a name shown over a villager or animal when a player looks at it.

Options for `armor_stand` (the way to make a person: a knight, a farmer, a statue, a mannequin):
- `"armor"`: `{"head": item, "chest": item, "legs": item, "feet": item}`, any subset. An item is a name
  (`"iron_helmet"`, `"chainmail_chestplate"`, `"golden_boots"`, `"elytra"`) or, for leather armor, a dict with a
  colour: `{"id": "leather_chestplate", "color": "#7a1f1f"}` (a dye name such as `"blue"` also works). Coloured
  leather is how to dress ordinary people. The head can also wear `"player_head"`, `"zombie_head"`,
  `"skeleton_skull"`, `"carved_pumpkin"` or any block.
- `"hands"`: `{"right": item, "left": item}`: a tool, weapon, `"shield"`, `"torch"`, `"lantern"`, `"bread"`,
  `"fishing_rod"`, a block. Any item or block name from vanilla Minecraft 1.20.
- `"pose"`: `{"head": [x, y, z], "body": ..., "left_arm": ..., "right_arm": ..., "left_leg": ..., "right_leg": ...}`,
  rotations in degrees, any subset. For an arm or leg, x swings it forward and back: 0 hangs straight down, -90
  points straight forward, -180 straight up, 45 a little backward. z swings it sideways: for the right arm
  positive z lifts it out to its right, for the left arm negative z lifts it out to its left (90 is horizontal).
  For the head, positive x looks down, negative x looks up, and positive y turns it to the figure's right.
  Left to itself a stand has its arms at its sides and looks stiff: give every figure a pose that says what it
  is doing (one arm forward holding a sword, both arms up, a head tilted down at a workbench, legs apart
  mid-stride with the arms swinging the opposite way).
- To seat a figure, set both legs to `[-90, 0, 0]` and put its y about 0.7 below the top of the seat (a stair or
  slab, not a full block).
- `"small": True`: a child-sized stand. `"invisible": True`: only its armor and held items show (a floating
  helmet, an item hanging in the air). `"base": True`: keep the stone base plate (for a mannequin or a statue).

Options for villagers and animals:
- `"profession"` (villager): `farmer`, `fisherman`, `shepherd`, `fletcher`, `librarian`, `cartographer`, `cleric`,
  `armorer`, `weaponsmith`, `toolsmith`, `butcher`, `leatherworker`, `mason`, `nitwit` or `none`; it sets the clothes.
  `"biome"` (villager): `plains`, `desert`, `jungle`, `savanna`, `snow`, `swamp` or `taiga`.
- `"baby": True`: a young one. `"color"` (sheep): a dye name.
- `"wander": True`: let it walk around by itself instead of standing still. Only inside a closed pen or room, or
  it leaves.

Example: a guard by a gate, a seated villager-style figure, and two sheep.
```python
summon(30, 1, 20, "armor_stand", {
    "facing": "south",
    "armor": {"head": "iron_helmet", "chest": "iron_chestplate", "legs": "chainmail_leggings", "feet": "iron_boots"},
    "hands": {"right": "iron_sword", "left": "shield"},
    "pose": {"right_arm": [-40, 0, 10], "left_arm": [-30, 0, -15], "head": [0, 20, 0]}})
safeSetBlock(36, 1, 24, "spruce_stairs", {"blockStates": {"facing": "north"}})   # a bench facing south
summon(36, 0.8, 24, "armor_stand", {
    "facing": "south",
    "armor": {"head": "player_head", "chest": {"id": "leather_chestplate", "color": "#3b5d8a"},
              "legs": {"id": "leather_leggings", "color": "brown"}, "feet": "leather_boots"},
    "hands": {"right": "bread"},
    "pose": {"left_leg": [-90, 0, 0], "right_leg": [-90, 0, 0], "right_arm": [-60, 0, 0], "head": [15, 0, 0]}})
for x, z in ((42, 30), (44, 31)):
    summon(x, 1, z, "sheep", {"facing": "west", "color": "white"})
```
