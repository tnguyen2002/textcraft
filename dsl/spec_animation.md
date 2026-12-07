## Animation

This build is animated: part of it moves in a loop in the game (windmill sails turn, a flag waves, a water wheel
spins, a lighthouse lamp sweeps, flames flicker). You draw the motion as frames with one more function:

```python
frame(ticks=10)   # start the next frame; it stays up for `ticks` game ticks (20 ticks = 1 second, 2 to 200)
```

- Build everything that does not move first, with the usual calls. The first `frame()` call keeps all of that as
  the static part.
- After each `frame()`, draw what that frame shows. Every frame starts again from the static part (not from the
  frame before it), so draw the whole moving part in every frame. A block that one frame places and the next
  frame does not is removed again.
- The frames play in order and then loop: after the last frame comes the first. A still picture of the build
  shows the first frame.
- Use 2 to 8 frames. For steady motion give every frame the same ticks (4 to 10 looks smooth); vary ticks for a
  pause, such as a light that blinks on briefly.
- Keep the moving part small: at most a few hundred blocks change between frames. Animate the part the request is
  about, not the whole build.
- Put loops and `def` to work: a function that draws the sails at an angle, called once per frame with a
  different angle, is shorter and more even than drawing each frame by hand.
- In the game each frame is placed with `/setblock` by a command block hidden under the build, with normal
  block updates. So do not move sand, gravel, concrete powder, water, lava, redstone parts, doors or beds in a
  frame, and keep moving blocks off the faces of blocks that hold torches, ladders or similar.

Example: a windmill whose sails turn, in 4 frames.
```python
cx, cz = 32, 32
safeFill(cx - 3, 0, cz - 3, cx + 3, 12, cz + 3, "stone_bricks", {"mode": "hollow"})   # tower (static)
safeFill(cx - 4, 13, cz - 4, cx + 4, 13, cz + 4, "spruce_planks")                       # cap
hub = (cx, 9, cz - 4)                                                                   # sails on the north face
safeSetBlock(*hub, "oak_log", {"blockStates": {"axis": "z"}})

def sails(angle):
    for k in range(4):                                  # four sails, a quarter turn apart
        a = math.radians(angle + 90 * k)
        for r in range(1, 8):
            x = round(hub[0] + r * math.cos(a))
            y = round(hub[1] + r * math.sin(a))
            safeSetBlock(x, y, hub[2] - 1, "white_wool" if r > 2 else "oak_planks")

for step in range(4):
    frame(ticks=6)
    sails(22.5 * step)                                  # 4 frames x 22.5 degrees = a quarter turn, which loops
```
