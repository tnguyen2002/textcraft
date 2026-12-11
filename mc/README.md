# /build in Minecraft

Type `/build a cozy medieval cottage with a thatched roof` in a Minecraft world and the student model
(the base Qwen3.5-4B, no post-training; or Claude with `/build teacher`) writes a Python program that calls
two functions, `safeSetBlock` and `safeFill`, the program runs in the sandbox, and the blocks
appear in front of you, facing you.

```
Minecraft (Fabric mod, mc/mod)  --HTTP-->  build server (mc/server.py, on this Mac)  --Modal-->  vLLM on an H100 (mc/modal_app.py)
                                                                                    \--or-->  MLX on this Mac (--backend mlx)
```

![example: "a cozy medieval cottage with a thatched roof, a chimney and a small fenced garden" (medium)](examples/cottage.png)

## What a /build costs (Modal backend)

Measured Dec 3 2026 on an H100 ($0.001192/s):

| | time | GPU cost |
|---|---|---|
| warm build (container already up), 3 candidates, medium | ~12–15 s (first blocks after ~1.5 s) | ~$0.02 |
| first build after the container was idle (cold start: image + model load) | ~2.3 min | ~$0.17 |
| idle tail after your last build (`scaledown_window`, 120 s) | 2 min | ~$0.14 |

So a session of 10 builds costs roughly $0.27 + 10 × $0.02 + $0.14 ≈ **$0.60**; one isolated build ≈ $0.43.
The container stops by itself after 120 s idle (`TEXTCRAFT_BUILD_SCALEDOWN`), so nothing runs between sessions.
Cold starts measured 4.3 min the very first time and ~3 min with vLLM's compile cache on the volume; with the
FlashInfer and Triton JIT caches there too (`/vol/flashinfer_cache`, `/vol/triton_cache`) a cold start took 2.3 min.

**Pre-warm:** the mod asks the server to start the GPU when you join a world (`POST /warm`), so it is usually ready
by your first `/build`. That costs one cold start (~$0.15) per world join even if you don't build, plus ~$0.07 per
minute idle until you do; turn it off with `"prewarmOnJoin": false`, and use `/build warm` to start it by hand.

**Keep it on:** `/build gpu on` keeps one GPU running (Modal `min_containers=1`), so there are no cold starts at
all, at **~$4.29/hour whether you build or not**. `/build gpu off` lets it stop again. Safety nets: it is turned
off when you close the world, and by the server after 30 min without a build (`--gpu-max-idle`), and the
server resets it to off when it starts. The server prints each request's time and cost.

The MLX backend runs on your Mac and costs nothing: a small build (3 candidates) took 65 s here (a 4B model in bf16, measured Dec 3 2026), with no cold start once the server has loaded the model at startup.

## Setup

New to Minecraft mods? [INSTALL.md](INSTALL.md) walks through everything from buying the game to the first `/build`.

### 1. Build server

From the repo root (needs the Modal CLI, which `uv sync` installs, logged in to the account with the `textcraft` volume; pick a profile with `MODAL_PROFILE=<profile>`):

```bash
uv run modal deploy mc/modal_app.py      # once, and again after editing mc/modal_app.py; costs nothing until used
uv run python -m mc.server               # serves http://127.0.0.1:8765; keep this terminal open
```

Test it without Minecraft (the first call takes ~4 minutes while the GPU starts):

```bash
curl -s -X POST localhost:8765/build -H 'Content-Type: application/json' -d '{"prompt": "a small stone watchtower", "size": "small"}' | head -c 300
```

Options: `--n 1` candidate per try (the default; with `--n 3` three are sampled in parallel and the first that
runs is used, so the build you watched is swapped for another only if it failed),
`--tries 2` batches before giving up, `--port`, `--host 0.0.0.0` to let other machines on your network use it.

**Local MLX backend (free, no Modal):** download an MLX copy of the base Qwen3.5-4B from Hugging Face (~9 GB) and
point the server at it:

```bash
uv run hf download mlx-community/Qwen3.5-4B-bf16 --local-dir ~/textcraft-models/qwen3.5-4b-mlx
uv run python -m mc.server --backend mlx --mlx-model ~/textcraft-models/qwen3.5-4b-mlx
```

`mlx-community/Qwen3.5-4B-8bit` is about half the size and faster (not evaluated for quality). 
### 2. Minecraft + Fabric + the mod

1. Install **Minecraft Java Edition 1.20.1** (the block list the model was trained on is 1.20.1). In the
   official launcher, run version 1.20.1 once so its files are downloaded.
2. Install **Fabric Loader** for 1.20.1: download the installer from https://fabricmc.net/use/installer/,
   run it, choose *Client*, Minecraft version **1.20.1**, and click Install. This adds a
   "fabric-loader-1.20.1" profile to the launcher.
3. Download **Fabric API** for 1.20.1 (e.g. `fabric-api-0.92.x+1.20.1.jar` from
   https://modrinth.com/mod/fabric-api/versions?g=1.20.1) and put it in your mods folder:
   `~/Library/Application Support/minecraft/mods/` on macOS, `%APPDATA%\.minecraft\mods\` on Windows.
4. Build the mod and copy it to the same mods folder. Needs JDK 17 (`brew install openjdk@17`):

   ```bash
   cd mc/mod
   JAVA_HOME=/opt/homebrew/opt/openjdk@17 ./gradlew build
   cp build/libs/textcraft-build-0.1.0.jar ~/Library/Application\ Support/minecraft/mods/
   ```

5. Start the launcher with the **fabric-loader-1.20.1** profile.

### 3. Use it

Create a world with **cheats on** (`/build` needs operator permission, like `/fill`), or in an existing
world open it to LAN with *Allow Cheats: ON*. A flat creative world is easiest to start with. Then, with
the build server running:

```
/build a cozy medieval cottage with a thatched roof and a small garden
/build a gothic cathedral with flying buttresses and a rose window
/build teacher a stone well with a wooden roof        # written by Claude Opus 5.5 instead of the student
/build improve a lighthouse on a cliff                # the request is first rewritten into a detailed one
/build refs a gothic cathedral                        # Claude, first shown three pictures found by web image search
/build agent a pirate ship with three masts           # Claude, then it reviews renders of its build and revises it
/build teacher a walled medieval town
/build animate a dutch windmill with turning sails    # an animated build (the teacher); frames loop in the game
/build animate a lighthouse with a sweeping beam
/refine add a chimney and swap the roof for dark oak   # change your last build
/refine teacher make the windows taller                # the change written by Claude
/build batch 4 a japanese tea house                   # 4 candidates as holograms: ←/→ switch, Enter places, Backspace discards
/build pick 2      # or place candidate 2 by command; /build discard drops them
/build undo
/build warm
/build gpu on      # no cold starts until /build gpu off (~$4.29/hour)
/build gpu off
```

- **Batch holograms**: `/build batch <count> ...` writes `count` candidates of the request at once (the
  streams run side by side). With the mod also on your client (singleplayer, or the mod installed client-side),
  nothing is placed yet: the candidate you are looking at is drawn as a see-through ghost build (true block colours, like a schematic preview) where
  the build would stand, growing as its program streams in, and the top of the screen says which candidate it
  is, how far along it is and which keys do what. ← / → switch candidate, Enter places the one shown (terrain
  cleared, figures spawned, a build of its own for `/build undo` and `/refine`), Backspace discards them all;
  `/build pick <n>` and `/build discard` do the same by command, and `/build undo` also discards. The keys can
  be rebound under Options → Controls → Textcraft. Holograms leave out water and blocks without a block model
  (chests, signs, beds' block entities) and show no figures; those appear once a candidate is placed. Without
  the mod on the client, the candidates are placed side by side in a row instead, as before.
- Size: every build is `xlarge` (up to 128 blocks on every axis), the only size the student is trained on, so
  the command takes no size. The program runs on a 128×128×128 grid and the request says so.
- Reference pictures: `refs` (or `teacher refs`; also with `batch`; only Claude is shown
  pictures, so `refs` alone means the teacher) has the server write three image
  searches from the request, fetch one picture for each (Tavily, `TAVILY_API_KEY` in `.env`) and show them to
  Claude before it writes the build; chat lists each search with a link to its picture. Without the word the
  teacher builds from the text alone, so the two can be compared. `mc/references.py`.
- Model: put `teacher` first to have Claude Opus 5.5 write the build through the
  Anthropic API; without it the student on the server's backend writes it. The teacher needs
  `ANTHROPIC_API_KEY` in the server's environment or in the repo's `.env`, uses no GPU, writes one candidate
  per try, and streams like the student after a few seconds of thinking. A small build measured 12 s and
  ~$0.04 (Dec 6 2026). Change the model or its thinking effort with the server's `--teacher-model` and
  `--teacher-effort` (default `low`). Over HTTP it is `"model": "teacher"` in the `/build` or `/build/stream` body.
- **Blocks stream in while the model writes the program**: each time it finishes a top-level statement, the
  server runs the program so far in the sandbox and sends the change, so you watch the build go up (the
  floor first, then walls, roof, details). Parts can change or vanish mid-way when the program carves out or
  replaces earlier blocks, as it often does. With the default `--n 1` what you watch is the build you get. With `--n 3` the model writes 3 candidates in parallel and you watch the
  first; if it fails to run and another does, the build switches to that one at the end.
  Set `"stream": false` in the config to wait and place the finished build in one go instead.
- `agent` (in the model position) is the teacher in a review loop: it writes a program (blocks stream in
  as usual), the server renders the build from five views (four corners and top-down), shows the model the
  image plus any skipped calls, and the model changes the program with search/replace edits (only the lines
  that need it, not a rewrite); the changed build replaces the old one in one step. The first review always
  edits; after later ones the model may say it is done. `--agent-rounds 2` (the default) caps the revisions.
  Its system prompt also lists what good builds have (shape first, depth, a small palette, texture within
  a block family, gradients, restrained detail, context), which the review checks against. Renders are kept
  in `mc/logs/renders/` and each round's program in `mc/logs/builds.jsonl`. It needs the renderer
  (`render/viewer`, Node 22). Measured Dec 6 2026 on a medium forge: 74 s and about $0.25 in all, of which
  the edit round took about 14 s (a full rewrite of a large ship took about 50 s).
- A call with an invalid block name, block state or option is a warning, not an error: that call is skipped,
  the rest of the program runs, and the chat summary says how many calls were skipped. Python errors
  (syntax, a bad helper call, recursion) still fail the program, as does a program that places nothing.
- Both models write for the same two-function API, the helpers MC-Bench gives its models (wrappers over
  `/setblock` and `/fill`, with the modes keep, outline, hollow, and replace with a filter). There is no
  walls, line, cylinder, sphere, dome or roof helper; programs write those with loops (`dsl/spec.md`).
  The student is the base model reading that reference from its system prompt, so it fails much more often
  than the teacher: of four small builds on Dec 6 2026, two came out as real builds, one came back empty and one
  had no program that ran (invalid block names and states, a syntax error).
- `improve` (first, before any model word: `/build improve ...`, `/build batch 4 improve teacher ...`) has the
  request rewritten into a more detailed one before the build: same subject, with concrete form, Minecraft
  materials and features, scaled to the size limit. The rewrite is done by `--improve-model` on OpenRouter
  (`OPENROUTER_API_KEY`), shown in chat, and made once for a whole batch. Without the word every model, the
  default student included, gets the request as typed; over HTTP it is `"improve": true`.
- `/refine <change>` alters your last build instead of making a new one. The model is sent the original
  request, the program that produced the build and the change you asked for, and it writes only the code for
  the change. That code runs after the earlier program on the same grid (it can use its variables and
  functions, and removes blocks by filling them with air), and only the blocks that differ are placed, where
  the build stands. Use it as often as you like: each refinement's code is appended to the build's program
  under a `# Refinement: ...` comment, so the next `/refine` sees all of it. The size and the model are the
  build's (`/refine teacher <change>` has Claude write the change whichever model made the build; a build
  made by `agent` is refined by the teacher in one pass, without the review loop). Each refinement is its own
  `/build undo` step, and after undoing one, `/refine` works on the build as it was before it. It refines the
  newest build you have not undone, kept for as long as `/build undo` can reach it (`undoDepth`) and until the
  game restarts. A refinement that fails, or whose code changes no blocks, leaves the build as it was. Over HTTP it is
  `"refine": {"program": ..., "prompt": ...}` in the `/build` or `/build/stream` body (see `mc/server.py`).
- Chat shows progress while the model works (and during the cold start).
- The build's lowest layer is at your feet level, centred in front of you, 3 blocks away, with its front
  (the DSL's south side, where the model usually puts the door) turned toward you. Stand on flat ground
  facing an open area.
- Existing blocks inside the build's bounding box (terrain, trees) are cleared first so rooms are empty
  (while streaming, as the footprint grows). A streamed build is positioned by the size limit, since its
  final footprint is unknown when the first blocks arrive, so it can sit a little off-centre.
- Redstone: blocks are placed without block updates (so unsupported decorations stay put), then, once the
  build is finished, its redstone parts each get one update: dust connects, levers and torches power it, lamps
  light and powered pistons extend. Blocks that a piston pushes to a new position are not taken back by
  `/build undo`. TNT is never lit by this step, though a circuit that reaches it will light it.
- `animate` (`/build animate [teacher|base|sft] <description>`;
  the teacher unless another model is named) asks for an animated build: windmill sails turn, a flag waves, a lamp sweeps. The model draws the
  moving part as 2–8 frames with `frame()` (`dsl/spec_animation.md`, added to the request), and the mod plays
  them in a loop with command blocks: it writes each frame as a function into a datapack in the world
  (`datapacks/textcraft_anim`, one `anim_<id>` folder per build), reloads datapacks, and places one
  always-active repeating command block two blocks under the build that runs the clock every game tick (and
  sets the game rule `commandBlockOutput` to false, or every tick would print "Executed N commands" in chat). The
  animation keeps going whenever the area is loaded, also without the mod, and `/build undo` removes the
  command block and puts back every animated position. A medium windmill took 20 s and ~$0.08 (Dec 7 2026:
  4 frames, 305 moving blocks). Animated builds can't be `/refine`d yet. Command blocks work in
  singleplayer; a dedicated server needs `enable-command-block=true` in `server.properties`.
- `/build undo` restores what was there before (including chest contents), for your last 5 builds;
  during generation or placement it stops and takes back what was placed so far.

The mod also works on a dedicated Fabric 1.20.1 server (install it in the server's `mods/` folder;
clients don't need it). The server then calls the build server, so `serverUrl` must be reachable from it.

### Config

`config/textcraft-build.json` in the Minecraft folder (created on first launch):

| key | default | |
|---|---|---|
| `serverUrl` | `http://127.0.0.1:8765` | the build server |
| `prewarmOnJoin` | `true` | start the GPU when you join a world (`/build warm` does it by hand) |
| `stream` | `true` | place blocks while the model writes the program (`false`: place the finished build at once) |
| `gap` | `3` | empty blocks between you and the build |
| `clearArea` | `true` | clear existing blocks in the build's bounding box |
| `redstoneUpdates` | `true` | after a build is placed, connect its redstone dust and power its circuits (`false`: leave redstone exactly as placed, inert) |
| `blocksPerTick` | `4000` | lower it if large builds make the game stutter |
| `timeoutSeconds` | `420` | how long to wait for the server when `stream` is false (cold starts take ~3–4 min) |
| `undoDepth` | `5` | builds per player that `/build undo` can take back |

## Files

| Path | What |
|---|---|
| `mc/server.py` | HTTP build server: prompt formatting as in training, sampling, sandboxed execution, retries |
| `mc/modal_app.py` | Modal class serving the checkpoint with vLLM (H100, scales to zero after 120 s idle) |
| `mc/mod/` | Fabric mod (Java 17, Minecraft 1.20.1, Fabric Loom 1.7, Gradle 8.10) |
| `mc/mod/src/test/` | JUnit test: every blockstate string from the eval builds (1,253) parses into the exact state; rotation |
| `mc/examples/` | a build returned by the server and its render |

## Stopping Modal

The container stops itself after 120 s idle. To remove the deployment entirely:

```bash
uv run modal app stop textcraft-build
```
