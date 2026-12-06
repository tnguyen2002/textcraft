# Build DSL reference

You write a short Python program that builds a Minecraft structure by calling the functions below.

## World
- Grid: `0 <= x, y, z < SIZE` (SIZE = 64). **y = 0 is the first layer above the ground**; the ground itself is not part of the build.
- Directions: +x = east, −x = west, +z = south, −z = north, +y = up.
- All coordinate ranges are **inclusive** (`fill(0,0,0, 4,0,4, ...)` is a 5×5 floor).
- Blocks outside the grid are dropped (and counted against you). Keep the build inside the grid.
- Later calls overwrite earlier ones at the same position.

## Blocks
Minecraft Java 1.20.1 block IDs without the `minecraft:` prefix, optionally with block states in brackets:
`"stone_bricks"`, `"spruce_log[axis=x]"`, `"oak_stairs[facing=east,half=top]"`, `"oak_slab[type=top]"`.
- Unspecified states take vanilla defaults. Set `facing`/`half` on stairs, `type` on slabs, `axis` on logs/pillars.
- Stair `facing` is the direction you walk to go **up** the stair (its tall back side).
- Automatic: glass panes, iron bars, fences and walls connect to their neighbours. Doors and tall plants (`tall_grass`, `sunflower`, `rose_bush`, ...) get their upper half placed automatically. Place them once at the bottom position.
- Redstone works in the game: dust connects to its neighbours and circuits are powered once the build is placed. Dust (`redstone_wire`), repeaters and comparators need a solid block beneath them. Power sources: `lever[face=floor,powered=true]` (`face` is `floor`, `wall` or `ceiling`), `redstone_torch`, `redstone_block`, buttons, pressure plates. `repeater[facing=north,delay=2]` and `comparator` take their input from the `facing` side and output on the opposite side; `observer[facing=...]` watches the block on its `facing` side. Powered parts: `redstone_lamp`, `piston[facing=up]` / `sticky_piston` (`facing` is the direction the head pushes; place them retracted and leave the space in front free or movable), `dispenser`, `dropper`, `hopper`, doors and trapdoors.
- `"air"` removes blocks.

## Functions
```python
place(x, y, z, block, **states)        # one block; states as keywords also work: place(3,1,0,"oak_door",facing="south")
fill(x1, y1, z1, x2, y2, z2, block, hollow=False)   # box; hollow=True places only the 6 faces (interior untouched)
walls(x1, y1, z1, x2, y2, z2, block)   # only the 4 vertical side walls of the box (no floor/ceiling)
clear(x1, y1, z1, x2, y2, z2)          # set box to air (cut doorways, windows, interiors)
line(x1, y1, z1, x2, y2, z2, block)    # 1-block-thick straight line between two points
cylinder(cx, cy, cz, r, h, block, hollow=False, axis="y")
    # radius r (may be fractional, e.g. 3.5), length h, starting at (cx,cy,cz) and extending along +axis;
    # hollow=True places only the 1-thick curved wall (no caps)
sphere(cx, cy, cz, r, block, hollow=False)
dome(cx, cy, cz, r, block, hollow=False)            # upper half of a sphere: layers cy .. cy+r
roof_gable(x1, z1, x2, z2, y, block, axis="x", overhang=0, gable=None)
    # gable roof over footprint x1..x2 × z1..z2; eave (lowest) layer at height y; the ridge runs along `axis`.
    # With a *_stairs block, the slopes are correctly-facing stairs and the ridge row is the matching slab.
    # overhang extends the roof past the footprint; gable="oak_planks" fills the triangular end walls.
```
Also available: `SIZE`, `math` (sin, cos, sqrt, floor, pi, hypot, atan2, ...), a seeded `random`
(random.random(), randint(a, b), choice(seq), uniform(a, b), shuffle, sample), and plain Python:
variables, arithmetic, `for`/`while`/`if`, `def`, list comprehensions, f-strings, `range`, `min`, `max`, `abs`, ...
`math` and `random` are preloaded (`import math` / `import random` also work); no other imports.
No classes, try/except, or names starting with `__`. The program must finish in 2 seconds.
Fire, portals and technical blocks (barrier, light, command blocks) are not allowed; use `campfire`/`soul_campfire` for flames.

## Example
```python
# small spruce cabin, 9x7 footprint, centered in the grid
x0, z0 = 27, 28
x1, z1 = x0 + 8, z0 + 6
fill(x0, 0, z0, x1, 0, z1, "cobblestone")                  # foundation
walls(x0, 1, z0, x1, 4, z1, "spruce_planks")
for x, z in [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]:       # log corner posts
    fill(x, 1, z, x, 4, z, "stripped_spruce_log[axis=y]")
place(x0 + 4, 1, z0, "spruce_door", facing="south")
for x in (x0 + 2, x1 - 2):
    fill(x, 2, z0, x, 3, z0, "glass_pane")
roof_gable(x0, z0, x1, z1, 5, "dark_oak_stairs", axis="x", overhang=1, gable="spruce_planks")
fill(x1 - 1, 1, z1 - 1, x1 - 1, 9, z1 - 1, "bricks")      # chimney
place(x0 + 3, 1, z0 - 1, "lantern")
```
