# /build in Minecraft

Type `/build a cozy medieval cottage with a thatched roof` in a Minecraft world and the trained model
(DPO round 3, `checkpoints/dpo_r3`) writes a DSL program, the program runs in the sandbox, and the blocks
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

The MLX backend runs on your Mac and costs nothing: a small build (3 candidates) took 65 s here (bf16, measured Dec 3 2026), with no cold start once the server has loaded the model at startup.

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

Options: `--n 3` candidates per batch (sampled in parallel; the first that passes the quality filters wins),
`--tries 2` batches before giving up, `--port`, `--host 0.0.0.0` to let other machines on your network use it.

**Local MLX backend (free, no Modal):** download the MLX model from Hugging Face (~8.4 GB) and point the server at it:

```bash
uv run hf download tnguyen2002/textcraft-qwen3.5-4b-mlx --local-dir ~/textcraft-models/dpo_r3-mlx
uv run python -m mc.server --backend mlx --mlx-model ~/textcraft-models/dpo_r3-mlx
```

The full bf16 model is [tnguyen2002/textcraft-qwen3.5-4b](https://huggingface.co/tnguyen2002/textcraft-qwen3.5-4b). To make a
quantized MLX copy (~2× smaller and faster, not evaluated for quality), download it and run
`uv run python -m mlx_lm convert --hf-path <download dir> --mlx-path <out dir> -q --q-bits 8`.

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
/build small a stone well with a wooden roof
/build large a gothic cathedral with flying buttresses and a rose window
/build teacher a stone well with a wooden roof        # written by Claude Opus 5.5 instead of the trained model
/build teacher large a gothic cathedral
/build mcbench a stone well with a wooden roof        # Claude with only MC-Bench's two functions (setblock, fill)
/build improve a stone well                            # an LLM first rewrites the prompt with more detail
/build improve teacher large a gothic cathedral        # order: [improve] [teacher|mcbench] [size] description
/build undo
/build warm
/build gpu on      # no cold starts until /build gpu off (~$4.29/hour)
/build gpu off
```

- Sizes: `small` (≤16 blocks), `medium` (≤32, the default), `large` (≤64).
- Model: put `teacher` first (before the size, if any) to have Claude Opus 5.5 write the build through the
  Anthropic API; without it the trained model on the server's backend writes it. The teacher needs
  `ANTHROPIC_API_KEY` in the server's environment or in the repo's `.env`, uses no GPU, writes one candidate
  per try, and streams like the trained model after a few seconds of thinking. A small build measured 12 s and
  ~$0.04 (Dec 6 2026). Change the model or its thinking effort with the server's `--teacher-model` and
  `--teacher-effort`. Over HTTP it is `"model": "teacher"` in the `/build` or `/build/stream` body.
- **Blocks stream in while the model writes the program**: each time it finishes a top-level statement, the
  server runs the program so far in the sandbox and sends the change, so you watch the build go up (the
  floor first, then walls, roof, details). Parts can change or vanish mid-way when the program carves out or
  replaces earlier blocks, as it often does. The model writes 3 candidates in parallel and you watch the
  first; if it fails the quality filters and another passes, the build switches to that one at the end.
  Set `"stream": false` in the config to wait and place the finished build in one go instead.
- `mcbench` (in the model position) is for comparing output formats: the same Claude model as `teacher`,
  but its program may call only `safeSetBlock` and `safeFill`, the two helpers of MC-Bench's orchestrator
  (wrappers over `/setblock` and `/fill`, with their modes: keep, outline, hollow, replace with a filter).
  It has no walls, line, cylinder, sphere, dome or roof helper and must write those with loops. The grid,
  block list, sandbox, filters and automatic block states are the same as for the DSL (`dsl/mcbench.py`;
  the prompt is the teacher's with the two-function reference). It is not MC-Bench's own prompt, which is
  not in their public repos. A small build measured 25 s and ~$0.07 with `improve` (Dec 6 2026).
- `improve` (first word) sends the description to Claude (the `--teacher-model`, low effort) to be rewritten
  as a more detailed request: same subject, with concrete form, Minecraft materials and features, scaled to
  the size limit, at most ~90 words. The rewritten prompt is shown in chat and used for the build, with any
  model. It adds a few seconds and ~$0.01, and needs `ANTHROPIC_API_KEY` like the teacher. Over HTTP it is
  `"improve": true`.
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
| `defaultSize` | `medium` | size when the command names none |
| `gap` | `3` | empty blocks between you and the build |
| `clearArea` | `true` | clear existing blocks in the build's bounding box |
| `redstoneUpdates` | `true` | after a build is placed, connect its redstone dust and power its circuits (`false`: leave redstone exactly as placed, inert) |
| `blocksPerTick` | `4000` | lower it if large builds make the game stutter |
| `timeoutSeconds` | `420` | how long to wait for the server when `stream` is false (cold starts take ~3–4 min) |
| `undoDepth` | `5` | builds per player that `/build undo` can take back |

## Files

| Path | What |
|---|---|
| `mc/server.py` | HTTP build server: prompt formatting as in training, sampling, sandboxed execution, filters, retries |
| `mc/modal_app.py` | Modal class serving the checkpoint with vLLM (H100, scales to zero after 120 s idle) |
| `mc/mod/` | Fabric mod (Java 17, Minecraft 1.20.1, Fabric Loom 1.7, Gradle 8.10) |
| `mc/mod/src/test/` | JUnit test: every blockstate string from the eval builds (1,253) parses into the exact state; rotation |
| `mc/examples/` | a build returned by the server and its render |

## Stopping Modal

The container stops itself after 120 s idle. To remove the deployment entirely:

```bash
uv run modal app stop textcraft-build
```
