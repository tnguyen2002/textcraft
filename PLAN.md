# TextCraft — Text → Minecraft Structure, Post-Trained with VLM Preferences

Goal: a model that takes a text prompt ("a mossy stone watchtower with a spiral staircase") and produces a Minecraft build, then improves build quality through preference post-training (policy samples 2 candidates → VLM judge picks the better one → DPO).

> Note on "KPO": I'm assuming you meant **DPO** (Direct Preference Optimization), which fits pairwise "A beats B" data directly. **KTO** is the close cousin for unpaired good/bad labels. The pipeline below produces pairs, so DPO is the default. KTO is a drop-in swap if you later want to use single-sample thumbs-up/down data.

---

## 1. Key design decision: what the model outputs

Don't have the LLM write world files (`.mca` region files / NBT) directly. They're binary, huge, and unforgiving. Use a layered approach instead:

```
prompt ──► LLM ──► build program (Python + build API) ──► sandboxed executor ──► voxel grid (blocks[x,y,z])
                                                                           │
                                         ┌─────────────────────────────────┼───────────────────┐
                                         ▼                                 ▼                   ▼
                                  renderer (images                .schem / .litematic   write into a .mca
                                  for the VLM judge)              (WorldEdit/Litematica) world (amulet-core)
```

**Why code instead of raw block lists:** builds are highly repetitive (walls, floors, pillars, roofs). A 40×40×30 house is about 10k blocks as a list but about 40 lines as code. Code gives shorter outputs, structural regularity for free, and lets you start from a strong code-pretrained base model.

### The build API (two functions, safe, deterministic)

**Decision (Dec 6, 2026): the model calls two functions, `safeSetBlock` and `safeFill`**, the helpers MC-Bench gives
its models (wrappers over Minecraft's `/setblock` and `/fill`). They replaced the earlier ten-function DSL
(`place`, `fill`, `walls`, `clear`, `line`, `cylinder`, `sphere`, `dome`, `roof_gable`). The model-facing reference
is `dsl/spec.md`; the implementation is `dsl/api.py`.

```python
# The model emits only calls to these two functions plus plain Python (loops, math, variables, def).
safeSetBlock(x, y, z, blockType, options=None)            # one block
safeFill(x1, y1, z1, x2, y2, z2, blockType, options=None) # a box with inclusive corners
# options: {"blockStates": {"facing": "south"}, "mode": ..., "replaceFilter": "stone"}
# mode: "replace" (default; with replaceFilter only blocks of that type), "destroy", "keep" (only empty
#       positions), "outline" (the 6 faces), "hollow" (the 6 faces, interior becomes air)
```
- There are no shape helpers. Walls, roofs, circles, spheres and domes are written with loops and `def`, so
  programs carry more of the geometry themselves than with the old helpers.
- Block states go in the block string (`"oak_stairs[facing=east]"`) or in `options["blockStates"]`. Auto
  states still apply: panes, bars, fences and walls connect, and doors and tall plants get their upper half.
- **An invalid block name, block state or option is a warning, not an error:** that call is skipped and the
  rest of the program runs. Python errors (syntax, a bad helper call) and a program that places nothing still
  fail it.
- Grid **64×64×64**, y=0 is the first layer above the ground; **128×128×128** for the `xlarge` size.
- Minecraft Java 1.20.1 block IDs (`dsl/blocks_1_20_1.json`); fire, portals and technical blocks are refused.
  Redstone is documented (`dsl/spec.md` § Redstone) and works once placed in the game (the mod updates each
  redstone part after placing).
- Executor: run in a subprocess with no imports, a time limit (2 s), and a block-count cap, with AST
  whitelisting.

**Consequence:** every program written for the ten-function DSL (the teacher programs, SFT sets, DPO pairs and
eval builds of §5 and §8) no longer executes. They were removed from `data/` (still in git history at commit
`ac23ff3`), and the SFT and DPO checkpoints write the old DSL. Phases 2–4 have to be redone on the new API (§5).

### Export to Minecraft
- `.schem` (Sponge schematic) via `nbtlib` or `mcschematic`, pasted with WorldEdit. This is the simplest path.
- Direct world editing via **amulet-core** (writes blocks into a Java/Bedrock save). Use this for a "drop it into my world" feature.
- Visual validation: optionally run a headless Paper server to load and verify the schematic. This isn't needed in the training loop.

---

## 2. Rendering: Minecraft-looking screenshots for the judge

The judge should see builds the way a player would: real textures, block models (stairs, slabs, fences), and lighting. Flat colored cubes throw away most of what makes a build look good, and VLMs have seen far more real Minecraft screenshots than abstract voxel renders. The renderer runs once per sample in the inner loop (~40k per round), so it must be headless and parallel.

| Option | Fidelity | Throughput | Role |
|---|---|---|---|
| **prismarine-viewer (headless)**: three.js renderer using Minecraft's own block models and textures from your game install | Very close (simpler lighting) | Fast, scriptable, no game client | **Default for the training loop** |
| **Real game client**: Fabric mod pastes the build, positions camera at preset angles, saves screenshots; run under a virtual display (Xvfb), many instances in parallel | Exact | ~1–3 builds/s per instance, more fragile | Demos; use in the loop only if it measurably helps the judge |
| Chunky (path tracer) | Beautiful | Slow | Showcase images only |

- **Camera setup (fixed for every build):** 4 isometric corner views plus 1 top-down, tiled into one image of about 1024 px. Neutral ground plane, daytime lighting, and auto-framing to the build's bounding box.
- **Same renderer for judge validation and training.** Don't validate the judge on one kind of image and train with another.
- **Choosing between prismarine-viewer and the real client:** render the judge-validation set (§6) both ways. Only pay for the real client in the loop if judge accuracy improves noticeably.
- **Textures:** use the textures from your own game install for internal training only. Don't redistribute the texture files or a rendered dataset.

---

## 3. Pipeline overview

| Phase | What | Output |
|---|---|---|
| 0 | Infra: DSL, executor, renderer, exporter, judge harness | working `prompt → images` loop |
| 1 | Prompt generation | ~50k train prompts plus 500 frozen eval prompts |
| 2 | Cold-start SFT (critical; see below) | SFT policy that produces valid, sensible builds |
| 3 | Judge validation (no hand-labels) | judge prompt plus measured accuracy on ~1–2k auto-generated known-winner pairs |
| 4 | DPO: one round on the SFT model | DPO policy |
| 5 | Evaluation and export | win rates, demos, `.schem` files |

**Status (Dec 6, 2026):** phases 0–4 were completed on the ten-function DSL (DPO r3 beat SFT 59% / 63%, §5).
After the switch to the two-function API (§1), phase 0 and phase 3 (renderer, judge, filters) carry over
unchanged, phase 1 has a new prompt set (v2, §4), and phases 2 and 4 (SFT data, SFT, DPO) have to be rerun.
Until then the in-game `/build` serves the untrained Qwen3.5-4B with `dsl/spec.md` in its system prompt.

---

## 4. Phase 1: LLM-generated prompts

Generate with a strong LLM from a **combinatorial taxonomy** so prompts stay diverse instead of 50k variations of "medieval castle":

- **Category:** house, tower, castle, bridge, ship, statue/creature, tree, vehicle, temple, farm, shop, ruin, lighthouse, windmill, furniture-scale object, …
- **Style:** medieval, Japanese, modern, steampunk, desert, nordic, fantasy, sci-fi, rustic, gothic, …
- **Size:** small (≤16³), medium (≤32³), large (≤64³), and since v2 xlarge (≤128³)
- **Detail and constraints:** materials ("dark oak and cobblestone"), features ("two floors, balcony, chimney"), counts ("three towers"), colors.
- **Phrasing:** terse ("red barn") to verbose (3–4 sentences).

Then:
- Deduplicate by embedding similarity (cosine > 0.9 → drop).
- Hold out **500 eval prompts**, stratified by category and size. Freeze them and never train on them.
  - **Split (Dec 3, 2026):** `data/eval/prompts200.jsonl` (200) is the **validation** set, used to compare checkpoints between rounds. `data/eval/test300.jsonl` (the other 300) is the **test** set: untouched by training, model selection and judge validation. Run it only for the final evaluation, with both GLM-5.3 Flash and the Qwen3.8-27B referee.
- Tag each prompt with its taxonomy metadata so you can slice results later ("DPO helped houses but hurt creatures").

**Prompt set v2 (Dec 6, 2026), for the distillation rerun on the new API:** `data/prompts/v2/` has 9,765 train and
450 eval prompts (train and eval never share a prompt). It mixes six kinds (`prompts/taxonomy.py` `MIX_V2`,
assembled by `prompts/build_mix.py`):

| kind | train | what it is |
|---|---|---|
| scene | 3,500 | a subject in a setting at a moment, read as one composition (large, xlarge) |
| structure | 2,500 | the v1 kind: a building or object, drawn from the deduplicated v1 pool |
| terrain | 1,000 | a build led by its landform (large, xlarge) |
| creature | 1,000 | a creature or statue as the whole build |
| redstone | 1,000 | a working mechanism the player operates, in a casing |
| player | 765 | what a player types in chat: a well-known build, a landmark, a myth, a common base or room; casual, terse or short |

By size: 994 small, 1,938 medium, 4,372 large, 2,461 xlarge. Phrasing: terse, short, detailed and constrained
(about 30/30/25/15%). The v1 validation and test splits (`data/eval/prompts200.jsonl`, `data/eval/test300.jsonl`)
are still in the repo.

---

## 5. Phase 2: cold-start SFT (don't skip this)

DPO only *re-ranks* behavior the model already has. If both candidates crash or are random blobs, the judge's preference carries almost no signal. You need a policy that already produces valid, roughly on-prompt builds most of the time.

> **Rerun needed (Dec 6, 2026):** the zero-shot trial, teacher choice, SFT v1 and DPO results in this section and
> §8 were all measured on the ten-function DSL. Their programs no longer run under the two-function API (§1) and
> were removed from `data/` (in git history at `ac23ff3`); the checkpoints (`checkpoints/sft_v1`, `dpo_r3`) write
> the old DSL. They stay below as a record of what worked. On the new API: pick the teacher (pilot below), generate
> SFT data from prompt set v2 (§4), SFT, then one DPO round (§8). Not started yet.
>
> **Base model on the new API, zero-shot:** the in-game `/build` serves the untrained Qwen3.5-4B with `dsl/spec.md`
> as its system prompt. Of four small builds tried on Dec 6, 2026, two passed the filters, one came back empty and
> one had no program that ran (invalid block names and states, a syntax error). Not measured at scale yet.

**Policy / base model (decided): Qwen3.5-4B** (`lmstudio-community/Qwen3.5-4B-MLX-4bit` for zero-shot; full-precision weights for SFT). This one model is post-trained and generates the DPO candidates: it samples the 2 candidate builds per prompt, the judge compares them, and DPO updates it. A large open-weight model is the teacher for cold-start SFT data and judge-validation builds (see §5); it never generates candidates. Chosen over 8B for a faster loop and full fine-tuning on the Mac (~60 GB with Adam); expect it to need DPO more, since 100–200-line spatial programs are hard at this size. Picked over Granite 4.1 3B by a zero-shot run on the 100 trial prompts (below). Scale to ~8B only once the loop works; nothing else changes.

**Step 4 result (ten-function DSL; zero-shot, 100 prompts, temp 0.7, min_p 0.05, no thinking):**

| Model | Executed | Passed filters | Tokens/prompt | Notes |
|---|---|---|---|---|
| **Qwen3.5-4B** | 12% | 6% | ~3.1k | recognizable builds (train, fountain, towers); failures mostly format: 22 no code block, 17 unknown blocks, redefines DSL functions |
| Granite 4.1 3B | 5% | 3% | ~800 | mostly plain boxes; 39 unknown blocks / invented states |

Picked Qwen3.5-4B: more programs run, the ones that run resemble the prompt, and its failures are format errors that SFT on teacher programs should fix. Data: `data/programs/student_zeroshot_*`.

**SFT data (about 10–30k examples):**
1. For each training prompt, have the **teacher** write a DSL program (give it the API docs plus 3–5 example programs, which can themselves be LLM-written and filtered).

**Teacher (decided): a large open-weight model, not Claude.** We don't distill from Claude. **Chosen: DeepSeek V4.1 Flash** (`deepseek/deepseek-v4.1-flash-1017` on OpenRouter, $0.02 in / $0.20 out per 1M tokens): a sparse MoE with ~552B backbone parameters (~748B including its memory parameters) and only 8B/16B active per token, so it's strong and cheap. Confirm its license allows training on outputs before the SFT run. Validate it with the same 100-prompt trial used for Opus (execution rate, filter pass rate, renders); if quality falls clearly short, GLM-5.3 is the fallback. An earlier 100-build Opus trial was deleted; no Claude-written programs are kept anywhere in the data. Run the trial through a hosted OpenAI-compatible API. For the ~10k run, use the API or self-host with vLLM on GPU credits, whichever is cheaper per 1k programs.

   **Teacher pilot on the new API (Dec 6, 2026, `data/pilot/teachers_v1`, `programs/pilot_teachers.py`):** 50 v2
   prompts, one reply each, no repair round:

   | Teacher | Ran | Passed filters | Median time | Cost for 50 |
   |---|---|---|---|---|
   | Claude Opus 5.5, low effort | 50 | 50 | 23 s | $3.05 |
   | Claude Opus 5.5, medium effort | 49 | 49 | 81 s | $9.33 |
   | Muse Spark (open weights, OpenRouter) | 46 | 45 | 23 s | $1.17 |
   | DeepSeek V4.1 Flash (the v1 teacher) | 44 | 44 | 225 s | $0.82 |

   Side-by-side renders: `data/pilot/teachers_v1/index.html`. **Open decision:** the teacher for the rerun is not
   chosen. The v1 decision above (an open-weight teacher, no distilling from Claude) still stands unless it is
   changed; the pilot and `programs/generate.py` (Claude and Message Batches backends) now include Claude, so
   decide before the SFT data run.
2. Execute → keep only programs that run, hit a block count within the size bounds, and pass sanity filters (§7).
3. Render → score each with the VLM judge (absolute 1–10 rubric score) → keep the top ~50–60%.

**Training:** standard SFT with Halo (subclasses TRL's `SFTTrainer`), full fine-tune or LoRA r=64, 2–3 epochs, loss on completion tokens only.

**Exit criteria:** ≥85% execution success on eval prompts, and builds visibly resemble the prompt.

---

**SFT data run (ten-function DSL, decided Dec 2026):** DeepSeek with reasoning **off** (`--effort none`), providers pinned to FP8/FP4 (native precision), ~25k train prompts → filters → judge score → keep the best ~10k. Measured on 20–50 train prompts:

| Setting | $/1k programs | Executed | Passed filters |
|---|---|---|---|
| medium reasoning, any provider (trial) | $11.15 | 100% | 100% |
| low reasoning, pinned | $4.41 | 98% | 96% |
| **reasoning off, pinned** | **$0.54** | 90% | 80% |

Reasoning-off builds are slightly simpler on some prompts but comparable overall (`render/out/prep_reasoning_low_vs_off.jpg`); over-generating and filtering is far cheaper than paying for reasoning. A smaller teacher doesn't help: DeepSeek Flash already has about the lowest output price on OpenRouter, and the student's ceiling is the teacher's quality. OpenRouter's Batch API (`/api/v1/batches`, ~half price, async) can halve this again.

**Training framework (decided): [Halo](https://github.com/whitecircle/halo)** for SFT and preference training (DPO; SMPO/KTO as alternatives), on rented NVIDIA GPUs via Modal (Halo ships Modal support and Qwen3.5 dense recipes; it does not run on Apple silicon). Candidate sampling can stay on the Mac (mlx-lm on the converted checkpoint) or run on vLLM on the same GPU. This replaces mlx-lm/TRL for training.

---

**SFT v1 result (ten-function DSL, Dec 3, 2026):** 10k DeepSeek programs (reasoning off, $5.29) → 8,238 passed filters → GLM 1–10 scores ($2.08) → top 60% (score ≥ 6) = 4,942 rows. Halo full fine-tune of Qwen3.5-4B, 2 epochs, lr 1e-5, one Modal B200: 15 min of training, loss 0.68 → 0.28, eval loss 0.345. On the 100 eval prompts (temp 0.7, min_p 0.05, no system prompt): **93% executed, 87% passed filters** (untrained: 12% / 6%), ~1.7k tokens per reply. Builds now resemble the prompts and often the teacher's (`render/out/sft_v1_comparison.jpg`). Phase 2 exit criteria met.

---

**DPO rounds run before the one-round decision (ten-function DSL, Dec 3, 2026), 200 eval prompts, GLM pairwise both orders:**

| Model | Executed | Passed filters | vs SFT (win rate) | Notes |
|---|---|---|---|---|
| SFT v1 | 90% | 84% | — | |
| DPO r1 (2 cand/prompt, 2,278 pairs, lr 1e-6, β 0.1, +0.5 SFT term) | 91% | 80% | **54%** (60–36 when both valid) | eval reward accuracy ~chance, small real gain |
| DPO r2 (from r1; best-vs-worst of 4, 2,269 pairs, lr 3e-6) | 70% | 56% | 36% | both log-probs fell ~100 nats; lr too high, broke validity |
| **DPO r2b** (from r1; same r2 pairs, lr 1e-6, thinking-off template) | 90% | 78% | **56%** (65–27 when both valid); 54% vs r1 | |
| **DPO r3** (from r2b; best-vs-worst of 4, 1,900 pairs, 40% valid-vs-failed, lr 1e-6) | 91%* | 82%* | **59%** (76–21 when both valid); 55% vs r2b | **best**; eval loss 0.837 → 0.799, eval acc 0.59, margin +0.28 |
| DPO r4 (from r3; best-vs-worst of 4, 1,602 pairs, 40% valid-vs-failed, pairs dropped when chosen > 1.3x longer, lr 1e-6) | 88%* | 82%* | **45% vs r3** (34–52 when both valid) | regressed; eval loss 0.872 → 0.862, eval acc 0.66, but chosen log-prob slid −577 → −606 nats; replies got shorter (median 5,780 → 5,395 chars) |
| DPO r4b (from r3; same r4 candidates, no length guard, 1,819 pairs, SFT weight 1.0, lr 1e-6) | 88%* | 77.5%* | **44% vs r3** (35–48 when both valid) | regressed; eval loss 0.963 → 0.990, eval acc 0.61 → 0.55; chosen log-prob held steady but the preference margin barely moved (+0.03); replies longer (median 6,509 chars) |

Round 4 takeaway: two variants both lose to r3 (45%, 44%), so iterative DPO with this judge has plateaued at r3. A length guard costs quality (GLM rewards detail), and a heavier SFT term keeps log-probs steady but stops preference learning. Further gains likely need a better signal (stronger or ensembled judge, more candidates per prompt) rather than more rounds. GLM scores and verdicts are now saved per round (`judgments.json`), so pairs can be rebuilt with new settings for free.

\* with a 6,144-token sampling cap; at 4,096, 19/200 replies were cut off (83% / 74%). Replies grow each round (median 1,681 → 1,871 → 2,358 → 2,491 tokens).

**Final test (300 locked prompts, sampling cap 6,144):** SFT and DPO r3 both execute 90% / pass filters 81%. DPO r3 beats SFT **59% under GLM-5.3 Flash** (97–41 when both valid, 43–43 when only one is valid) and **63% under the independent Qwen3.8-27B referee** (118–40 when both valid), so the gain is not specific to the training judge.

Takeaways: judge agreement rose from 70% to 75% with best-vs-worst of 4; lr 3e-6 full fine-tune is too high for this setup. Halo's DPO rendered prompts with Qwen's default thinking-on generation prompt (`<think>\n`) while sampling uses thinking off; fix before the next round. DPO r3 is the best checkpoint on the ten-function DSL (`checkpoints/dpo_r3` on the Modal volume `textcraft`; public as `tnguyen2002/textcraft-qwen3.5-4b` on Hugging Face, run with the code at `ac23ff3`). Validity drifts down a little each round (84% → 80% → 78% pass), so watch it.

---

## 6. Phase 3: VLM judge

### Judge model
- **Open (recommended for scale):** a large open VLM (Qwen-VL-class, 72B-ish) served with vLLM on 2–4 GPUs. It's cheap per judgment and fully reproducible.
- **API (higher quality, costs money):** Claude, GPT, or Gemini vision models. A good option is an open judge for training plus an API judge for evaluation.

### Judge prompt (pairwise)
Inputs: the text prompt, Image A (multi-view tile), Image B (multi-view tile).
Rubric, scored in order of importance:
1. **Prompt adherence:** right object, features, materials, and counts.
2. **Structural coherence:** looks like a real build. No floating junk, sensible proportions, enclosed where it should be.
3. **Detail and craft:** depth in walls (not flat planes), varied materials, stairs/slabs used for shape.
4. **Aesthetics.**

Ask for brief reasoning, then a final `{"winner": "A"|"B"|"tie", "confidence": 1-5}`.

### Bias controls (important)
- **Position bias:** judge every pair twice with A and B swapped. Keep the pair only if both orders agree. Expect to drop 20–40%.
- **Ties or low confidence:** drop them.
- **Size and verbosity bias:** VLMs tend to prefer bigger, busier builds. Monitor mean block count of chosen vs. rejected samples. If chosen builds are consistently larger, add "don't reward size by itself" to the rubric and/or length-normalize (see SimPO / LD-DPO).

### Validation without hand-labeling
No human labels. Instead, build a **judge-validation set of ~1,000–2,000 pairs** (cheap, because it's generated automatically), stratified by category and size, where the correct winner is known from how the pair was made:

1. **Degradation pairs (known winner = the original).** Take a good build (from the frontier-LLM SFT data that passed filters) and corrupt it:
   - delete 10–40% of blocks in a region (holes, missing roof),
   - add floating noise blocks,
   - collapse detail (replace stairs/slabs with full blocks, flatten wall depth),
   - swap to clashing or random materials,
   - break symmetry, or squash/stretch proportions.
   Use mild, medium and severe levels. Mild pairs tell you how fine-grained the judge's taste is.
2. **Prompt-mismatch pairs (known winner = the matching build).** For prompt P, pair P's build against a decent build made for a different prompt ("windmill" vs. a lighthouse). This tests prompt adherence.
3. **Size-controlled pairs.** Pair a good build against a degraded version that is *larger* (padded with filler walls or extra blocks). If the judge picks the bigger one, it has size bias.
4. **Ensemble agreement on real policy pairs.** Run 2–3 different VLM judges (e.g. the open judge plus 1–2 API models) on ~1,000 real candidate pairs. Treat unanimous verdicts as pseudo-gold and measure each judge against them.

**Targets:** ≥90% on medium/severe degradations and prompt-mismatch pairs, clearly above 50% on mild ones, and no size bias on size-controlled pairs. Iterate on the judge prompt, view layout, and renderer until you hit them. **This is the highest-leverage week of the project.** A bad judge means DPO optimizes the wrong thing.

**Judge test results (data/judge/pairs_v1, 300 pairs, each judged in both orders):**

| Judge | Strict (both orders right) | Accuracy on kept pairs | Medium (strict / kept) | Severe | Mismatch | Size-trap bias | $/1k judgments |
|---|---|---|---|---|---|---|---|
| GLM-5.3 Flash, full-res 1536px (OpenRouter) | **89%** | **96%** | 87% / 95% | 94% / 97% | 100% | 1% | $0.49 |
| GLM-5.3 Flash, 1024px | 85% | 96% | 84% / 93% | 88% / 97% | 100% | 2% | $0.25 |
| Qwen3.8-27B, 1024px (OpenRouter) | 82% | 95% | 76% / 91% | 95% / 97% | 100% | 5% | $0.99 |
| Qwen3.5-9B 4-bit, local MLX, 1024px | 70% | 94% | 57% / 93% | 86% / 98% | 80% | 7% | free (4.3 s each) |
| Gemma 4 31B, Nemotron 3.5 VL (18-pair pilots) | ~50% | | | | | | dropped |

Position bias was ~50% for all finalists. Full resolution matters: at 1024px judges miss small-scale damage such as flattening (GLM flatten/medium 25% -> 75% at 1536px). Weak spots for every judge: flattened detail (17 pairs; noisy) and mild proportions (likely barely visible).

**Decision:** training judge = GLM-5.3 Flash at 1536px (~$20 per 40k-judgment DPO round); referee = Qwen3.8-27B (different family). The local 9B judge is accurate when consistent but drops too many pairs and fails medium damage, so it isn't used for now.

**Known limitation:** without humans, you can't catch biases that *all* the VLM judges share. Mitigate with the programmatic filters (§7), size monitoring, and an auto-generated gallery each round of the top- and bottom-ranked builds. That's for eyeballing for a minute, not labeling.

---

## 7. Hard programmatic filters (cheap, catch reward hacking)

**Removed (Dec 6, 2026).** On the v2 prompt set (scenes, terrain, floating islands, underwater builds) every build these checks flagged that was looked at was fine: the "floating" parts were clouds or islands the prompt asked for and the "blobs" were water. The `filters/` package is deleted; a build now only has to run and place blocks, and looks are left to the judge. The original design follows for the record.

Apply before the judge. A sample failing these automatically loses its pair (or the pair is dropped if both fail):
- Program executes within the time limit.
- Block count within bounds for the prompt's size tag. Not empty, not a solid filled cube.
- **Floating fraction:** less than X% of blocks disconnected from the main component or ground (flood fill).
- Not filling more than ~70% of the bounding-box volume (blob detector).
- Uses at least 2 distinct block types (unless the prompt asks for one).

These also become eval metrics.

---

## 8. Phase 4: DPO (one round on the SFT model)

**Decision (Dec 4, 2026): DPO is a single round on top of the SFT warm start, not iterative rounds.** Candidates
are sampled from the SFT model, judged, and turned into pairs, and the SFT model is trained once on them with
itself as the frozen reference. Rounds 2–4 below were run before this decision and are kept as a record; they
cost more and regressed as often as they helped (r2 and both r4 variants lost ground). All rounds so far were on
the ten-function DSL; on the two-function API (§1) the round runs on the new SFT model once it exists.

```
prompts = sample fresh train prompts (not used for SFT)
for each prompt:
    candidates = sft.sample(prompt, n=2–4, temperature=1.0, min_p=0.05)
    execute + filter, render
    winner = judge(A,B) and judge(B,A)   # keep only consistent, non-tie (best vs worst when n > 2)
pairs  = {(prompt, chosen, rejected)}
policy = DPO(sft, ref=sft, pairs)
evaluate on the frozen validation set, then once on the locked test set
```

**Sampling temperature 1.0–1.5 (decided: high):** the two candidates must differ substantially, or the judge's choice carries little signal and many pairs end up as ties or inconsistent verdicts. Use **min_p** truncation (0.05–0.1) instead of top_p. min_p scales the cutoff to the top token's probability, which keeps code coherent at temperatures where top_p sampling breaks syntax. Sweep temperature ∈ {1.0, 1.2, 1.5} on ~200 prompts and use the highest one that keeps execution rate ≥ ~70%. Track execution rate: a candidate that fails the filters (§7) simply loses its pair, and pairs where both fail are dropped. If execution rate drops, raise min_p before lowering temperature.

**Why on-policy:** pairs sampled from the SFT policy itself are far more informative than an offline dataset from another model. Iterating (re-sampling from each new policy) was tried for four rounds and plateaued at r3; one round keeps the cost and the risk of validity drift down.

**Upgrade once it works:** sample **n=4–8** per prompt instead of 2, and pair best vs. worst (via a pairwise tournament or the judge's absolute score). This gives much stronger signal per prompt at the same training cost.

**DPO settings (starting point, TRL `DPOTrainer`):**
- β = 0.1 (try 0.05–0.3). LR 5e-7 (full) or 5e-6 (LoRA). 1 epoch. Batch size 64–128.
- Reference model = the SFT model (frozen copy).
- Add a small SFT/NLL term on the chosen response (RPO-style, α≈0.2). This helps stop DPO from pushing down the likelihood of *both* responses, which often breaks code validity.
- Monitor: reward margin, chosen/rejected log-probs, **execution success rate** (if it drops, β is too low or LR is too high), and mean block count (size hacking).

**Later alternatives:** if DPO plateaus, switch to **GRPO** with judge-derived rewards (e.g. win rate against a fixed anchor build, or an absolute judge score) plus filter penalties. It's more compute-heavy but fully online.

---

## 9. Phase 5: evaluation

On the frozen 500 eval prompts, every round:
| Metric | How |
|---|---|
| Execution success % | executor |
| Filter pass % | §7 checks |
| **Win rate vs. SFT baseline** | pairwise judging with **a different VLM than the training judge** (e.g. an API model). This catches the policy overfitting to its own judge's quirks. |
| Ensemble win rate | 2–3 different VLM judges; report agreement and majority-vote win rate |
| Prompt adherence proxy | CLIP/SigLIP similarity between prompt and renders |
| Diversity | variety across samples for the same prompt (watch for mode collapse) |

Slice everything by taxonomy category and size.

---

## 10. Compute estimate (adjust once you share your hardware)

Assuming 8× H100/A100-80GB:
- **Policy (Qwen3.5-4B):** SFT takes about 1 h. The DPO run about 1–2 h with full fine-tune and ZeRO-3, or less with LoRA.
- **Sampling:** 20k prompts × 2 samples with vLLM takes minutes.
- **Judge (72B VLM, vLLM, 4 GPUs):** about 40k judgments for the DPO round (two orders) at roughly 1–2 s amortized each with batching, so about 1–3 h. This is usually the bottleneck. Scale by running more judge replicas.
- **Rendering:** negligible if GPU-batched.
- The DPO round (sample → render → judge → train → eval) fits comfortably in about half a day.

Scaling to 14B–32B policy is straightforward once the loop is stable.

---

## 11. Suggested repo layout

```
textcraft/
  dsl/            # API, sandboxed executor, block palette + states
  render/         # voxel mesher, multi-view renderer, textures/colors
  export/         # .schem writer, amulet world writer
  prompts/        # taxonomy, generation script, dedup, eval split
  judge/          # pairwise + absolute judge prompts, bias controls, validation-set generator (degradations, mismatches)
  filters/        # floating/blob/size checks
  data/           # generated programs, pairs (jsonl), renders
  train/          # sft.py, dpo.py (TRL + accelerate/deepspeed configs)
  eval/           # eval harness, win-rate reports
  scripts/        # run_round.sh orchestrating one DPO round
```

---

### Local-first milestone (Apple silicon, before renting GPUs)

The dev machine (M5 Max, 128 GB unified memory) can run the whole loop at small scale. Prove the loop end to end here first; the GPU run then changes only scale and the trainer/sampler backend.

| Stage | Local tool | Notes |
|---|---|---|
| Policy SFT | `mlx-lm` (full fine-tune or LoRA) | the Qwen3.5-4B policy; full fine-tune (~48 GB with Adam) fits in 128 GB |
| Candidate sampling | `mlx-lm` generate | the Qwen3.5-4B policy samples 2 candidates per prompt; batched |
| Rendering | `render/viewer/render.js` | already local |
| Judge | `mlx-vlm`, ~7B Qwen-VL / Gemma class, 4- or 8-bit | same model as the small-judge test |
| DPO | `mlx-lm-lora` (community; DPO/ORPO/GRPO) or TRL on MPS as fallback | confirm which works before committing |

Scope:
1. 1–2k Claude-written SFT programs (run a 100-item trial first and report measured cost per 1k before the full run).
2. SFT the Qwen3.5-4B policy (full fine-tune or LoRA); check the Phase 2 exit criteria on a subset of eval prompts.
3. 1–2 DPO rounds on ~1k prompts × 2 samples, judged by the local VLM in both orders.
4. Success = execution rate holds and win rate over SFT > 50% under a *different* judge.

Keep data formats backend-neutral (chat-format SFT JSONL; `{prompt, chosen, rejected}` DPO JSONL) and hide the trainer/sampler behind a thin interface (MLX locally, TRL + vLLM on CUDA), so moving to GPUs is a config change. MLX LoRA adapters can be fused and exported to Hugging Face format.

## 12. Milestones

1. **Week 1:** DSL, executor, renderer, `.schem` export. Generate ~10 example programs with a frontier LLM and render them.
2. **Week 2:** prompt generation, frontier-LLM SFT data, judge harness, auto-generated judge-validation set (~1–2k pairs), judge tuning.
3. **Week 3:** SFT Qwen3.5-4B and hit the Phase 2 exit criteria.
4. **Week 4:** the DPO round end to end. Confirm win rate over SFT exceeds 50% with the held-out judge.
5. **Weeks 5–6:** n>2 sampling, β/size-bias tuning, ensemble-judge eval, scale model size (each a single DPO round on the SFT model).

Weeks 1–4 were done on the ten-function DSL. **Next, on the two-function API (§1):** choose the teacher (§5 pilot),
generate and filter SFT data from prompt set v2, SFT Qwen3.5-4B to the Phase 2 exit criteria, then the DPO round
and the final test with both judges.

## 13. Biggest risks

- **Judge quality** is the ceiling of the whole system. Spend the time on judge validation; with no human labels, biases shared by all VLM judges are the main blind spot.
- **Reward hacking:** size inflation, decorative noise that VLMs like. Mitigate with filters, monitoring, and a held-out judge.
- **Code validity collapse during DPO:** mitigate with the NLL term, conservative LR, and tracking execution rate.
- **Longer programs on the two-function API:** with no shape helpers, roofs, walls and curves are loops, and
  xlarge builds use a 128³ grid. Watch reply length against the 6,144-token sampling cap (replies were cut off at
  4,096 on the old DSL) and the 16,384-token context of the serving model.
- **Rendering legibility:** if the judge can't tell builds apart from the images, nothing downstream works. Validate that the judge can reliably pick a gold build over a degraded version first, as a sanity test.
