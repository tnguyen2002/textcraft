# Build DSL reference

You write a short Python program that builds a Minecraft structure by calling the functions below.

## World
- Grid: `0 <= x, y, z < SIZE` (SIZE = 64). **y = 0 is the first layer above the ground**; the ground itself is not part of the build.
- Directions: +x = east, −x = west, +z = south, −z = north, +y = up.
- All coordinate ranges are **inclusive** (`safeFill(0,0,0, 4,0,4, "stone")` is a 5×5 floor).
- Blocks outside the grid are dropped (and counted against you). Keep the build inside the grid.
- Later calls overwrite earlier ones at the same position.

## Blocks
Minecraft Java 1.20.1 block IDs without the `minecraft:` prefix, optionally with block states in brackets:
`"stone_bricks"`, `"spruce_log[axis=x]"`, `"oak_stairs[facing=east,half=top]"`, `"oak_slab[type=top]"`.
- Unspecified states take vanilla defaults. Set `facing`/`half` on stairs, `type` on slabs, `axis` on logs/pillars.
- Stair `facing` is the direction you walk to go **up** the stair (its tall back side).
- Automatic: glass panes, iron bars, fences and walls connect to their neighbours. Doors and tall plants (`tall_grass`, `sunflower`, `rose_bush`, ...) get their upper half placed automatically. Place them once at the bottom position; a door's upper half replaces whatever block is above it.
- Redstone works in the game; see the Redstone section at the end.
- `"air"` removes blocks.

## Functions
There are exactly two building functions (they work like the /setblock and /fill commands):
```python
safeSetBlock(x, y, z, blockType, options=None)
    # one block. options is a dict: {"blockStates": {"facing": "south"}, "mode": "replace"}
    # mode: "replace" (default), "destroy" (same result here), "keep" (only if the position is empty)
    # "replaceFilter": "stone" also works here: the block is set only if a block of that type is there now
safeFill(x1, y1, z1, x2, y2, z2, blockType, options=None)
    # a box with inclusive corners. options: {"blockStates": {...}, "mode": ..., "replaceFilter": "stone"}
    # mode: "replace" (default; with replaceFilter, only blocks of that type are replaced), "destroy",
    #       "keep" (only empty positions), "outline" (only the 6 faces; interior untouched),
    #       "hollow" (the 6 faces, and the interior becomes air)
```
Block states go either in the block string (`"oak_stairs[facing=east]"`) or in `options["blockStates"]`.
There are no helpers for walls, lines, circles, spheres, domes or roofs: build them yourself with loops and `def`.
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
safeFill(x0, 0, z0, x1, 0, z1, "cobblestone")                      # foundation
for x in (x0, x1):                                                  # four walls
    safeFill(x, 1, z0, x, 4, z1, "spruce_planks")
for z in (z0, z1):
    safeFill(x0, 1, z, x1, 4, z, "spruce_planks")
for x, z in [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]:               # log corner posts
    safeFill(x, 1, z, x, 4, z, "stripped_spruce_log", {"blockStates": {"axis": "y"}})
safeSetBlock(x0 + 4, 1, z0, "spruce_door", {"blockStates": {"facing": "south"}})
for x in (x0 + 2, x1 - 2):
    safeFill(x, 2, z0, x, 3, z0, "glass_pane")
for i in range(4):                                                  # gable roof, ridge along x, 1 block overhang
    y = 5 + i
    safeFill(x0 - 1, y, z0 - 1 + i, x1 + 1, y, z0 - 1 + i, "dark_oak_stairs", {"blockStates": {"facing": "south"}})
    safeFill(x0 - 1, y, z1 + 1 - i, x1 + 1, y, z1 + 1 - i, "dark_oak_stairs", {"blockStates": {"facing": "north"}})
    for x in (x0, x1):                                              # triangular end walls under the roof
        safeFill(x, y, z0 + i, x, y, z1 - i, "spruce_planks", {"mode": "keep"})
safeFill(x0 - 1, 9, z0 + 3, x1 + 1, 9, z0 + 3, "dark_oak_slab")    # ridge
safeFill(x1 - 1, 1, z1 - 1, x1 - 1, 9, z1 - 1, "bricks")           # chimney
safeSetBlock(x0 + 3, 1, z0 - 1, "lantern")
```

## Redstone
Blocks are placed exactly as the program writes them, and then every redstone part gets one update, so the circuit comes alive: dust connects to its neighbours, sources power it, lamps light, pistons move. Nothing checks the circuit for you. A part that the game would not let a player place there is still placed, and breaks or does nothing once the circuit runs. So build the mechanism first, keep it small, and trace it before you decorate around it.

- Sources: `lever[face=wall,facing=south]` (`face` is `floor`, `wall` or `ceiling`; on a wall, `facing` points away from the block it is on; add `powered=true` to start switched on), buttons and pressure plates (same idea; a plate lies on the block below it), `redstone_torch`, `redstone_block`. A lever, button or plate powers the block it is attached to. A powered solid block switches on dust and parts that touch it.
- Dust (`redstone_wire`) carries power for 15 blocks; a `repeater[facing=north,delay=1]` renews it (input on its `facing` side, output on the opposite side; `comparator` is laid out the same way). Dust powers the solid block it lies on and the block it runs into. It climbs or drops one block per step when the block diagonally above is not covered.
- Dust, repeaters and comparators must lie on a full solid block that never moves. Not on a piston, not on a block a piston pushes, not on glass, bottom slabs or stairs. Dust on a piston breaks off as soon as the piston extends.
- Powered parts: `redstone_lamp`, `piston[facing=east]` and `sticky_piston` (`facing` is the direction the head pushes), `dispenser`, `dropper`, `hopper`, doors, trapdoors, fence gates, `note_block`. They switch on when a powered block or a source touches them. A piston takes power on any side but its head. A piston also switches on when power reaches the space directly above it, which is how the lower piston of a stacked pair is driven in the example.
- Pistons: place them retracted, with the block they push in front of the head and free space beyond it. A sticky piston pulls that one block back. A piston moves at most 12 blocks and cannot move obsidian or blocks with an inventory (chests, furnaces, hoppers, dispensers). Attach nothing (dust, levers, torches, lanterns, doors) to a block that moves.
- `observer[facing=east]` watches the block on its `facing` side and pulses out of its back.
- Flying machine: two halves that move one block in turn, and it only works in the layout of the second example, so copy it (mirror it to fly another way). Back half: an observer, a `piston` pointing the way it flies, and a slime block on the observer. Front half: a slime column on the piston's head, with a `sticky_piston` pointing backward (its head against the back half's slime) and an `observer[facing=up]` on top of it, both stuck to that column. The piston pushes the front half; the upper observer, having moved, pulses the sticky piston, which pulls the back half after it; the rear observer, having moved, pulses the piston again. Slime drags every block that touches it, so nothing else may touch the slime: hold the machine up under the rear observer only, and keep the ground, the casing and decoration at least one block away from it and from the whole path. It starts when the block the rear observer watches changes, so put a `note_block` there for the player to right-click, and it flies until it meets `obsidian`.
- Write the starting state the way the circuit would settle: lever off with pistons retracted is always safe.
- Before the decoration, trace the power in comments: source, the block it powers, each dust position, the block under or beside each part, the part. If one link is diagonal or has a gap, it does not work. Then keep the casing clear of the moving blocks and leave the lever, button or plate where the player can reach it.

Example: a working 2×2 piston door (tested in the game). Power path: lever, the wall block it is on (27, 3, Z), the dust on top of that block, along the dust to the blocks above the upper pistons (29, 3, Z) and (34, 3, Z), the upper pistons beneath them, and the lower pistons through the space above them.
```python
# 2x2 piston door in a stone wall, worked by a lever (off: open, on: closed)
Z = 32                                                     # the wall runs along x at z = Z; doorway x = 31..32, y = 1..2
safeFill(26, 0, Z - 2, 37, 0, Z + 2, "polished_andesite")  # floor
safeFill(26, 1, Z, 37, 4, Z, "stone_bricks")               # wall
safeFill(29, 1, Z, 34, 2, Z, "air")                        # space for the door blocks and the pistons
for y in (1, 2):
    safeSetBlock(29, y, Z, "sticky_piston[facing=east]")   # left pair pushes east, retracted
    safeSetBlock(30, y, Z, "polished_andesite")            # door block on each piston's head
    safeSetBlock(34, y, Z, "sticky_piston[facing=west]")   # right pair pushes west
    safeSetBlock(33, y, Z, "polished_andesite")
safeFill(27, 4, Z, 34, 4, Z, "redstone_wire")              # dust on the solid row y = 3, over both piston pairs
safeSetBlock(27, 3, Z + 1, "lever[face=wall,facing=south]")  # on the wall's south face, at (27, 3, Z)
safeFill(26, 5, Z, 37, 5, Z, "stone_brick_slab")           # cap that hides the dust
```

Example: a working flying machine (tested in the game). Right-click the note block: the rear observer sees it change and the machine flies east, one block every half second, until its slime meets the obsidian post.
```python
# slime flying machine on a launch pillar; flies east (+x) along z = Z, from x = 27..29 to the post at x = 39
Z = 32
safeFill(26, 0, Z - 1, 39, 0, Z + 1, "smooth_stone")        # runway on the ground, well below the machine
safeFill(26, 1, Z, 27, 2, Z, "stone_bricks")                # pillar: under the note block and the rear observer, no slime above it
safeSetBlock(26, 3, Z, "note_block")                        # the start button; it stays behind
safeSetBlock(27, 3, Z, "observer[facing=west]")             # back half: watches the note block, pulses east into the piston
safeSetBlock(28, 3, Z, "piston[facing=east]")               # back half: pushes the front half east
safeSetBlock(27, 4, Z, "slime_block")                       # back half: on the observer; the sticky piston pulls this
safeFill(29, 3, Z, 29, 5, Z, "slime_block")                 # front half: slime column on the piston's head
safeSetBlock(28, 4, Z, "sticky_piston[facing=west]")        # front half: stuck to the column, head against the back slime
safeSetBlock(28, 5, Z, "observer[facing=up]")               # front half: stuck to the column, pulses down into the sticky piston
safeFill(39, 1, Z, 39, 5, Z, "obsidian")                    # the stop: pistons cannot push obsidian
```
