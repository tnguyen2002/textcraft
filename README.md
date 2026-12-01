# textcraft

Text → Minecraft build model, post-trained with VLM-judged preferences (2 candidates per prompt → judge picks the better one from 5 rendered views each → DPO). The full design is in [PLAN.md](PLAN.md).

## Status

- **Prompts:** done. 53,004 train and 500 eval prompts in `data/prompts/` (see `stats.json`).
- **Renderer:** working prototype. It renders 5 views per build with real Minecraft textures, plus A-vs-B comparison sheets.
- **Next:** building DSL and sandbox executor, Claude-written builds, and a small-judge vs Claude-judge comparison.

## Setup on a new machine

Requirements: [uv](https://docs.astral.sh/uv/), Node 20+, and an Anthropic API key.

```bash
uv sync --extra embed            # Python deps (embed extra = sentence-transformers for dedup)
cd render/viewer && npm install  # renderer deps; postinstall patches two prismarine-viewer bugs
export ANTHROPIC_API_KEY=...     # add to your shell profile to keep it
```

On headless Linux, the renderer's `gl`/`canvas` packages also need system libraries (`libxi-dev libglu1-mesa-dev libglew-dev pkg-config libcairo2-dev libpango1.0-dev libjpeg-dev libgif-dev librsvg2-dev`) and a virtual display or `xvfb-run`.

## Layout

| Path | What |
|---|---|
| `prompts/taxonomy.py` | category / style / size / phrasing axes used to sample prompt specs |
| `prompts/generate.py` | generates prompts with Claude (resumable; reports token cost) |
| `prompts/finalize.py` | exact + embedding near-dup removal (cosine ≥ 0.96), stratified 500-prompt eval split |
| `render/test_builds.py` | hand-made test builds; defines the build JSON format (`palette` + `[x, y, z, i]` blocks) |
| `render/viewer/render.js` | headless 5-view renderer (prismarine-viewer); `--pair a.json b.json` writes an A-vs-B sheet |
| `render/viewer/patch-viewer.js` | fixes upstream bugs (stairs treated as air; 1.18+ section offset) |
| `data/prompts/` | generated prompt data (`raw.jsonl` before dedup, `train.jsonl`, `eval.jsonl`, `stats.json`) |

## Common commands

```bash
uv run python -m prompts.generate --target 60000           # generate prompts
uv run python -m prompts.finalize                           # dedup + split
python3 render/test_builds.py                               # write test builds to render/examples/
cd render/viewer && node render.js --out ../out --pair ../examples/cottage.json ../examples/cottage_damaged.json
```
