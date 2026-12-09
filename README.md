# textcraft

Text → Minecraft build model, post-trained with VLM-judged preferences (2 candidates per prompt → judge picks the better one from 5 rendered views each → DPO). The full design is in [PLAN.md](PLAN.md).

**Earlier trained model (Hugging Face):** DPO round 3 on Qwen3.5-4B, [tnguyen2002/textcraft-qwen3.5-4b](https://huggingface.co/tnguyen2002/textcraft-qwen3.5-4b) (bf16) and [tnguyen2002/textcraft-qwen3.5-4b-mlx](https://huggingface.co/tnguyen2002/textcraft-qwen3.5-4b-mlx) (MLX). It writes the earlier 10-function DSL, so it only works with the code at commit [`ac23ff3`](https://github.com/tnguyen2002/textcraft/tree/ac23ff3), not with this branch.

## Status

- **Prompts:** done. 53,004 train and 500 eval prompts in `data/prompts/` (see `stats.json`).
- **Renderer:** working prototype. It renders 5 views per build with real Minecraft textures, plus A-vs-B comparison sheets.
- **Build API + executor:** the model writes a Python program that calls two functions, `safeSetBlock` and `safeFill` (the helpers MC-Bench gives its models; wrappers over `/setblock` and `/fill`). It replaced the earlier ten-function DSL (`fill`, `walls`, `roof_gable`, ...) on Dec 6 2026. Invalid block names, states and options are warnings (the call is skipped). AST-whitelisted Python, run in a subprocess with a time limit; auto pane/fence/wall connections and door halves. The model-facing reference is `dsl/spec.md`.
- **Student:** `/build` now runs the base Qwen3.5-4B with the reference in its system prompt and no post-training. The SFT and DPO checkpoints, and the programs under `data/` (teacher, SFT, DPO, eval), were written in the earlier DSL and no longer execute; retraining on the two-function API is not done.
- **Next:** Claude-written builds for ~100 eval prompts, known-winner judge-validation pairs, small-judge vs Claude-judge comparison.
- **To do:** let the student place people and animals. `summon()` (`dsl/spec_entities.md`: armor stands, villagers, animals) is only documented to the teacher (`/build teacher`); the student has never seen it. It needs teacher programs that use `summon()` in the training data and a retrain, and the renderer has to draw entities before the judge can score them.

## Minecraft: `/build` in-game

Type `/build <description>` in Minecraft Java 1.20.1 (Fabric) and the model (the base Qwen3.5-4B, or Claude with `/build teacher`) generates the build and places it in front of you. Quick start (step-by-step install from scratch in [mc/INSTALL.md](mc/INSTALL.md); costs and config in [mc/README.md](mc/README.md)):

```bash
uv run modal deploy mc/modal_app.py      # once: vLLM on a Modal H100, scales to zero after 120 s idle
uv run python -m mc.server               # local build server on http://127.0.0.1:8765
cd mc/mod && JAVA_HOME=/opt/homebrew/opt/openjdk@17 ./gradlew build   # mod jar in mc/mod/build/libs/
```

Then install Fabric Loader + Fabric API for 1.20.1, copy the jar to `.minecraft/mods/`, open a world with cheats on, and type `/build a stone watchtower` (always up to 128 blocks across; `/refine <change>` to alter the last build, `/build undo`). A warm build takes ~15 s and ~$0.02 of GPU; the first after an idle period adds a ~4 min cold start (~$0.27).

## Setup on a new machine

Requirements: [uv](https://docs.astral.sh/uv/), **Node 22** (not newer), and an Anthropic API key.

```bash
uv sync --extra embed            # Python deps (embed extra = sentence-transformers for dedup)
export ANTHROPIC_API_KEY=...     # add to your shell profile to keep it
```

The renderer's native modules (`gl`, `canvas`) have no prebuilt binaries for Apple silicon on current Node, so they compile from source. On macOS that needs Node 22 (they fail to build on Node 26), Cairo/Pango libraries, and a `python` executable on PATH (gl's build calls bare `python`):

```bash
brew install node@22 pkgconf cairo pango libpng jpeg giflib librsvg pixman   # node@22 is keg-only; your default node is unchanged
mkdir -p ~/.local/pyshim && ln -sf /Library/Developer/CommandLineTools/usr/bin/python3 ~/.local/pyshim/python
cd render/viewer && PATH=~/.local/pyshim:/opt/homebrew/opt/node@22/bin:$PATH npm install   # postinstall patches prismarine-viewer
export TEXTCRAFT_NODE=/opt/homebrew/opt/node@22/bin/node   # used by dsl.run --render
```

On headless Linux, the renderer's `gl`/`canvas` packages also need system libraries (`libxi-dev libglu1-mesa-dev libglew-dev pkg-config libcairo2-dev libpango1.0-dev libjpeg-dev libgif-dev librsvg2-dev`) and a virtual display or `xvfb-run`.

## Layout

| Path | What |
|---|---|
| `prompts/taxonomy.py` | category / style / size / phrasing axes used to sample prompt specs |
| `prompts/generate.py` | generates prompts with Claude (resumable; reports token cost) |
| `prompts/finalize.py` | exact + embedding near-dup removal (cosine ≥ 0.96), stratified 500-prompt eval split |
| `dsl/spec.md` | model-facing reference (World, Blocks, Functions, Example), used in the system prompt |
| `dsl/api.py` | voxel grid + the two building functions (`safeSetBlock`, `safeFill`, with MC-Bench's modes: keep, outline, hollow, replace with a filter) and auto block states |
| `dsl/sandbox.py`, `dsl/worker.py`, `dsl/executor.py` | AST whitelist + restricted builtins; subprocess per program with time/CPU limits; `execute()` / `execute_many()` |
| `dsl/blocks.py`, `dsl/blocks_1_20_1.json` | block-state validation (table exported by `render/viewer/export-blocks.js`) |
| `tests/test_dsl.py` | DSL / sandbox / executor tests (`uv run pytest`) |
| `render/test_builds.py` | hand-made test builds; defines the build JSON format (`palette` + `[x, y, z, i]` blocks) |
| `render/viewer/render.js` | headless 5-view renderer (prismarine-viewer); `--pair a.json b.json` writes an A-vs-B sheet |
| `render/viewer/patch-viewer.js` | fixes upstream bugs (stairs treated as air; 1.18+ section offset) |
| `mc/server.py`, `mc/modal_app.py`, `mc/mod/` | in-game `/build`: local build server, Modal vLLM endpoint, Fabric 1.20.1 mod ([mc/README.md](mc/README.md)) |
| `data/prompts/` | generated prompt data (`raw.jsonl` before dedup, `train.jsonl`, `eval.jsonl`, `stats.json`) |

## Common commands

```bash
uv run python -m prompts.generate --target 60000           # generate prompts
uv run python -m prompts.finalize                           # dedup + split
python3 render/test_builds.py                               # write test builds to render/examples/
uv run python -m dsl.run prog.py --out-dir builds/ --render render/out/dsl   # execute DSL programs (+ render)
uv run pytest                                               # tests
cd render/viewer && $TEXTCRAFT_NODE render.js --out ../out --pair ../examples/cottage.json ../examples/cottage_damaged.json
```
