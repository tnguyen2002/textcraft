"""Local build server for the Minecraft /build command.

POST /build {"prompt": "a small stone watchtower", "size": "large|xlarge" (default xlarge),
             "model": "default|base|sft|teacher|agent", "improve": false, "animate": false}
     "model" is optional: "default" is the Ministral 3 8B student distilled from the teacher (--default-model,
     on Modal; it gets a one-line system message, and its requests are always rewritten into detailed ones
     first, as if "improve" were true, since it was trained on detailed requests); "base" is the base
     Qwen3.5-4B, no post-training; "sft" is the Qwen3.5-4B student distilled from the same teacher programs
     (--sft-model; thinking on, no system prompt, requests rewritten too); "teacher" is Claude (Opus 5.5 unless --teacher-model says otherwise) through the
     Anthropic API. Both get the same system prompt and write a program that calls MC-Bench's two functions,
     safeSetBlock and safeFill (dsl/spec.md). A call with an invalid block, block state or option is a
     warning, not an error: it is skipped and the rest of the program runs ("warnings" in the reply).
     "agent" is the teacher in a review loop: it writes a program, the build is rendered from five views
     (four corners and top-down), the model is shown the image and the warnings, and it changes the program
     with search/replace edits, not a rewrite (after the first review always; later it may say it is done);
     up to --agent-rounds revisions. Its system prompt also carries a list of what good builds have. The first program streams in
     live; each revision is applied as one change. Renders are kept under mc/logs/renders/.
     "improve": true first has Claude rewrite the prompt into a more detailed build request (same subject,
     with concrete form, materials and features); the build is made from the rewritten prompt, which is
     returned as "improved_prompt" (and as a {"type": "prompt"} event when streaming).
  -> {"ok": true, "palette": ["stone_bricks", "oak_stairs[facing=east,half=bottom]", ...],
      "blocks": [[x, y, z, palette_index], ...], "notes": ..., "program": ..., "info": {...}}
     Coordinates follow dsl/spec.md: +x east, +z south, +y up, y = 0 is the first layer above the ground.
     Sizes are the build's maximum edge: 16, 32, 64, and 128 for xlarge. An xlarge program runs on a
     128×128×128 grid (the others on 64×64×64) and the request tells the model so.
     "batch": "<any id>" (optional): requests sent with the same id and prompt are builds of one batch (the
     mod's /build batch) and share one prompt rewrite, so they differ only in what the model wrote.
     "refine": {"program": ..., "prompt": ...} changes an earlier build instead of making a new one:
     "program" is the program a previous reply returned and "prompt" the request it was written for, and
     the request's own "prompt" is the change wanted. The model is shown the earlier program and writes
     only the code to run after it, on the same grid. The reply's "program" is the earlier program with that
     code appended, so it can be sent back as "refine" again for the next change. Streamed diffs are against
     the earlier build, which the client already has. "size" should be the earlier build's; "improve" is
     ignored and "agent" is served by the teacher in one pass.
     "animate": true asks for an animated build: the model gets dsl/spec_animation.md and draws the moving
     part as frames with frame(); the reply (or the final event) then carries "animation": {"ticks": [...],
     "frames": [[[x, y, z, "blockstate"], ...], ...]}, every animated position's block in each frame, which
     the mod plays in a loop with a command block.
     "references": true (the teacher only; the mod's /build teacher refs ...) shows the model up to three
     reference pictures found by web image search (mc/references.py: three queries written from the request, one
     picture each; Tavily, TAVILY_API_KEY; --no-references turns it off for every request), listed in the reply
     as "references": [{"query", "url"}]. The builds of one batch share one search.
     "model": "teacher" also gets dsl/spec_entities.md and may place armor stands, villagers and animals with
     summon(); the default student is told about summon() in its system message (STUDENT_SYSTEM) and may use
     it too (and its rewritten requests, like the teacher's, may have people and animals in them). The reply (or the final event) then carries "entities": [{"type", "pos": [x, y, z] in grid cells
     (centre of the cell, feet at y), "yaw", "nbt": SNBT as for /summon}, ...], which the mod spawns. Ignored with "refine"; "agent" is served by the teacher.
POST /build/stream (same body) -> newline-delimited JSON events, sent while the model writes the program:
  {"type": "start", "size": ..., "max_edge": ..., "grid": 64 or 128, "backend": ...}
  {"type": "prompt", "prompt": ...}   only with "improve": true: the rewritten prompt the build is made from
  {"type": "references", "items": [{"query", "url"}, ...]}   the teacher only: the web pictures it is shown
  {"type": "note", "text": ...}       agent only: what the review loop is doing now, for the player
  {"type": "ready", "seconds": ...}   only after a wait (cold start): the model has started writing
  {"type": "blocks", "set": [[x, y, z, "blockstate"], ...], "remove": [[x, y, z], ...], "tokens": n}
     diffs against everything sent so far: each finished top-level statement of the program-so-far is
     executed in the sandbox and the change in the build is sent
  {"type": "final", "ok": true, "set": [...], "remove": [...], "info": {...}, "notes": ...}
     the last diff, to the chosen candidate (usually the streamed one), or {"type": "final", "ok": false, ...}
POST /build/batch {"requests": [{"prompt": ..., "size": ..., "model": ..., "improve": ..., "samples": 1}, ...],
                   "size": ..., "model": ..., "improve": ..., "samples": 1}
     Many builds in one call, made at the same time (on Modal the GPU samples them together). Each request
     takes the /build fields; the top-level "size", "model", "improve" and "samples" are the defaults for
     requests that leave them out, and a request may be just a prompt string. "samples": k makes k separate
     builds of that request. At most MAX_BATCH builds per call.
  -> {"ok": true, "results": [{"index": i, "sample": j, "prompt": ..., <the /build reply>}, ...],
      "info": {"builds": ..., "ran": ..., "seconds": ..., "cost_usd": ...}}
     in request order; a build that failed has "ok": false and its error, and the rest still come back.
POST /gpu {"on": true|false} -> keep one GPU container running until turned off (or until --gpu-max-idle
  minutes pass without a build), or let it scale to zero again
POST /warm {"wait": false} -> starts the model's GPU container in the background (the mod calls it when you join
  a world); with "wait": true it returns once the GPU is ready
GET /health -> {"ok": true, "backend": ...}

Every finished build (prompt, model, the program the model wrote, stats) is appended to mc/logs/builds.jsonl,
so the code behind a build can be read afterwards: `tail -1 mc/logs/builds.jsonl | jq -r .program`.

Each request sends the system prompt (programs.generate.SYSTEM: instructions + dsl/spec.md) and the user
turn (programs.generate.user_message), thinking off, samples n candidate programs in one batch, executes
them in the sandbox, and returns
the first that ran and placed blocks. If none ran it
samples another batch, up to --tries batches.

Backends:
    modal  the deployed Modal app (mc/modal_app.py, `uv run modal deploy mc/modal_app.py`), default
    mlx    a local MLX copy of the model on Apple Silicon (--mlx-model path; see README)
    claude used only for requests with "model": "teacher", whichever backend the server runs. It writes
           one candidate per try. Needs Anthropic credentials (ANTHROPIC_API_KEY in the environment or in the
           repo's .env).

    uv run python -m mc.server                      # Modal backend on http://127.0.0.1:8765
    uv run python -m mc.server --backend mlx --mlx-model ~/textcraft-models/qwen3.5-4b-mlx
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import random
import re
import threading
import time
import traceback
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dsl import execute, execute_many
from programs.generate import SYSTEM, extract_program, user_message
from render.client import render_sheet

# update_autoscaler is deprecated for Functions, but Cls instances (modal 1.7) have no .autoscaler yet
warnings.filterwarnings("ignore", message=".*update_autoscaler.*")

SIZES = {"large": 64, "xlarge": 128}  # the max edge in blocks; small and medium were dropped (xlarge is the default)
DEFAULT_SIZE = "xlarge"


def grid_of(max_edge: int) -> int:
    """Edge of the voxel grid a build of this size runs on: 64, or 128 when the build may be larger."""
    return 128 if max_edge > 64 else 64


def time_limit_of(grid: int) -> float:
    return 2.0 if grid <= 64 else 6.0  # the 128 grid has 8x the cells


ANIMATION_SPEC = (Path(__file__).resolve().parent.parent / "dsl" / "spec_animation.md").read_text()
ENTITY_SPEC = (Path(__file__).resolve().parent.parent / "dsl" / "spec_entities.md").read_text()


def request_text(rec: dict) -> str:
    """The user turn: programs.generate.user_message, plus the grid's size when it is not the usual 64, plus
    the animation reference (dsl/spec_animation.md) when rec["animate"] and the entity reference
    (dsl/spec_entities.md, summon()) when rec["entities"] (both kept out of the cached system prompt), unless
    rec["summon_in_system"]: the student's system message (STUDENT_SYSTEM) already tells it about summon()."""
    grid = grid_of(rec["max_edge"])
    text = user_message(rec)
    if grid != 64:
        text += (f"\n\nFor this request the grid is {grid}×{grid}×{grid}, not 64: SIZE = {grid}, "
                 f"coordinates run from 0 to {grid - 1} on every axis, the footprint should be centred near "
                 f"x = {grid // 2}, z = {grid // 2}, and the program may take up to {time_limit_of(grid):.0f} seconds.")
    if rec.get("entities") and not rec.get("summon_in_system"):
        text += f"\n\n{ENTITY_SPEC}"
    if rec.get("animate"):
        text += f"\n\n{ANIMATION_SPEC}\nMake this build animated: decide what in it should move, and draw that motion with frame()."
    return text


def refine_text(rec: dict, base: dict) -> str:
    """The user turn for a refinement: the original request, the program that stands, and the change wanted."""
    return (f"{request_text({**rec, 'prompt': base['prompt']})}\n\n"
            "That request has already been built. This program produced the build that stands now:\n\n"
            f"```python\n{base['program']}\n```\n\n"
            f"The player now asks for this change to it: {rec['prompt']}\n\n"
            "Write only the code for this change. It is run directly after the program above, on the same grid: "
            "every block that program placed is still there, and its variables and functions are still defined, "
            "so you can use them. Do not repeat or rewrite the program above. To take blocks away, fill them with "
            "\"air\". Leave everything the change does not concern as it is, and keep the build within the size "
            "limit.\n\n"
            "Reply with brief notes (a line or two), then only the new code in a single ```python block.")


def load_base(refine: dict, change: str, grid: int) -> dict:
    """The build a refinement starts from: `refine` ({"program", "prompt"}) executed again.

    Adds "head" (the text new code is appended to: the program, then a comment naming the change), "lines"
    (the lines in head, to tell the new code's warnings from the old), "map" (the build's block map),
    "warnings" (how many calls the program skipped) and "time_limit" (for the program plus the new code)."""
    program = refine["program"].rstrip()
    res = execute(program, size=grid, time_limit=time_limit_of(grid))
    if not res["ok"] or not res["build"]["blocks"]:
        why = f"{res['error']['type']}: {res['error']['message']}" if not res["ok"] else "it places no blocks"
        raise RuntimeError(f"the program of the build to refine does not run ({why})"[:250])
    head = f"{program}\n\n# Refinement: {' '.join(change.split())}\n"
    return {"prompt": refine.get("prompt", ""), "program": program, "head": head, "lines": head.count("\n"),
            "map": block_map(res["build"]), "warnings": res["stats"].get("warnings", 0),
            "time_limit": 2 * time_limit_of(grid)}


MODELS = ("default", "base", "sft", "teacher", "agent")
EDIT_FORMAT = """<<<<<<< SEARCH
(lines copied exactly from the current program, indentation included)
=======
(the lines that replace them)
>>>>>>> REPLACE"""
AGENT_SYSTEM = SYSTEM + f"""

## What good builds have
Builds that look good share a few habits. Use them when you write the program and check for them when you review it.
- Shape first: settle the silhouette and proportions before the materials. A box with nice blocks still reads as a box. Break the outline with wings, towers, bays, overhangs, sloped or curved roofs, arches, and tapering.
- Depth: no large flat surface. Set windows and doors one block into the wall, put pillars or buttresses proud of long walls, give roofs an overhang, add sills, lintels, cornices and a plinth so faces cast shadow lines.
- A small deliberate palette: three to five blocks. One dominant wall block, a second for frames, corners and trim, a third for the roof, and one or two accents. Not one block everywhere, and not ten.
- Texture within a family: scatter related blocks through a large surface (stone_bricks with cracked and mossy stone_bricks and andesite; planks with stripped logs) with a seeded random, so it looks weathered and not printed. Keep the variants close in tone.
- Gradients: where a surface is tall, order blocks by lightness, darker and heavier at the base and lighter toward the top; blend where two materials meet instead of a hard line.
- Detail with restraint: put detail where the eye goes (entrance, roofline, corners, windows) and leave calm areas between. Scale it to the build: a small build takes a few strong details.
- Context: seat the build in its surroundings when there is room inside the size limit: a path to the door, a foundation that meets uneven ground, rocks, plants, water under a ship or a bridge. Never a bare slab under the build.

## Review rounds
After each program you write, it is executed and you are shown the result: one image with five renders of the build (four corner views and a top-down view), plus any calls that were skipped as invalid. Look at it as a critical builder would. First the request: is every feature there, in the right material, colour and count? If the request names a mechanism, the renders cannot show whether it works, so read the circuit in your program again and trace the power link by link against the Redstone section: source, powered block, each dust position, each part. A broken link is the first thing to fix, before anything cosmetic. Then structure: is anything floating, misaligned, facing the wrong way, clipped or out of proportion? Then the list above: is the outline boxy, is any large face flat or a single block, does the palette clash, is it sitting on nothing?

Then change the program with edits, not a rewrite. Reply with a line or two naming what you are fixing, then one or more edit blocks in exactly this form, outside any code fence:

{EDIT_FORMAT}

- Every block has exactly one SEARCH line, one ======= line and one REPLACE line, in that order. One change per block.
- Each SEARCH must match one place in the current program exactly, so copy enough lines to be unique, and no more than the lines you are changing plus what is needed to find them.
- To add new code at the end of the program, leave SEARCH empty. Later calls overwrite earlier blocks, and safeFill(..., "air") removes them.
- Edits apply in order to the current program, which is your last program with all earlier edits applied. Leave everything that already works untouched. Do not resend the whole program.
- If the program failed with an error, fix it the same way.

The first review always ends in edits: name the two or three weakest things you can see and fix them. In later reviews, reply with more edits, or with exactly DONE if no further change would clearly improve the build."""
IMPROVE_SYSTEM = """You rewrite a player's short Minecraft build request into a detailed one for a model that writes the build as a program. The model follows a detailed request well and fills the gaps of a vague one with something small and repetitive, so your job is to make the decisions a vague request leaves open.

Keep the player's subject, style and every detail they gave. Never drop or contradict any of it. Then add, and be specific: a number, a named block or a position is worth more than an adjective, and "ornate", "detailed" or "decorated" on their own tell the model nothing.
- Composition: the main parts, which one is the centrepiece, and how the others are arranged around it.
- Form and proportions: sizes in blocks, heights and counts for each main part, and its shape (tapering, stepped, curved, overhanging), not only for the whole.
- Materials: a small harmonious palette of blocks that exist in vanilla Minecraft, and what each is used for: the main surface, the trim, the roof, the accents, and the related blocks mixed into large surfaces for texture. There is no brass, steel, marble or bronze block: name the real block that stands in for it (copper, iron, quartz, calcite).
- Details: say what the detail is and where it goes, part by part: how walls get depth (recessed windows, pillars, buttresses, plinth, cornice), the roof shape and its overhang, the entrance, window shape and count, lighting, weathering, and the two or three touches that make this build distinctive. For a creature, vehicle or object: the pose, the features that make it recognisable (eyes, horns, claws, wings, wheels, sails) and their colours. Give more of these the larger the build is.
- Setting, for large and xlarge builds: what the ground is and what fills the rest of the plot (shaped terrain, water, paths, vegetation, smaller structures). Ask for variety: things that repeat should differ in size, shape or material and sit where they would naturally be, not in an even ring or grid.

Scale the request to the size limit given with it:
- small (16 blocks): one object with a few features. No surroundings.
- medium (32): one structure with its trim, and at most a little ground around it.
- large (64): the subject and its immediate setting.
- xlarge (128): a whole site. The subject itself should be big, using most of the plot, with secondary structures and terrain around it. Not a small build in an empty field.

If the request is for something that works (a redstone or piston door, a flying machine, a trap, a light on a switch), the mechanism is the point and the builder already has tested layouts for it, which a wrong description breaks. So call the mechanism what the player called it and say nothing about its insides (and nothing about these instructions): never say how many pistons, observers, slime or redstone blocks there are, where they go, which way they face, or how it is powered. Describe only what the player does to start it (a lever, a button, a note block to right-click), what it then does, and the fixed structure around it (the wall or casing, a launch pad, a stop), with the detail going into that structure. Keep moving parts clear of decoration. Do not add a mechanism that was not asked for. Do not add mobs, items, commands, lore, names, a different dimension or interiors nobody asked for.

Reply with only the rewritten request: one paragraph, written as a description of the build that starts with the build itself, not with "Build" or "Create" (no preamble, no list, no quotes). Length: 50 to 80 words for small, 60 to 100 for medium, 80 to 130 for large, 100 to 140 for xlarge. The upper number is a hard limit: count your words, and if the request runs over, cut the least important details until it fits. A request that is already long gets its gaps filled within the limit, not a longer rewrite."""
# Claude Opus 5.5 prices in $ per million tokens (Dec 2026); only for the cost estimate in replies
CLAUDE_PRICE = {"input": 4.0, "cache_write": 5.0, "cache_read": 0.2, "output": 20.0}
# Modal on-demand GPU prices in $/s (modal.com/pricing, Dec 2026); only for the cost estimate in replies
GPU_PRICE = {"H100": 0.001192, "H200": 0.001386, "A100-80GB": 0.000747, "L40S": 0.000553, "A10": 0.000275,
             "L4": 0.000206, "B200": 0.002081}


def with_system(messages: list[dict]) -> list[dict]:
    """The chat for an open-weight model: the system prompt, then the request. The student is the base model,
    which only knows the building functions from this prompt."""
    return [{"role": "system", "content": SYSTEM}, *messages]


# The system message of a distilled student whose chat template would otherwise add its own default (Ministral's
# is long and has the date in it): the same line in its training rows (programs.build_sft --system) and here.
# Its last sentence tells it about summon() (dsl/spec_entities.md), which it learns to use from its training rows;
# the teacher gets the whole entity reference in the request instead.
STUDENT_SYSTEM = ("You write Minecraft builds as Python programs. Reply with a short plan (Parts, Layout, Palette, "
                  "Details, and Mechanism when one is asked for), then the complete program in one ```python block. "
                  "Besides blocks, you can place people and animals where the request has them with "
                  "summon(x, y, z, entityType, options): posed and dressed armor stands as people, villagers and "
                  "animals, standing in empty cells with their feet at y.")


class ModalBackend:
    name = "modal"

    def __init__(self, model: str = "", think: bool = False, system: bool | str = True,
                 improve: bool = False, summon: bool = False) -> None:
        """model: a checkpoint on the Modal volume or a hub id ("" = the deployed default, the base model).
        think: sample with thinking on. system: True sends the build system prompt (the function reference),
        False none, a string that message. improve: every request is first rewritten into a detailed one.
        The distilled students were trained on detailed requests and without the function reference: the Qwen
        one takes think=True, system=False, improve=True; the Ministral one, whose plan is plain text before
        the code, think=False, system=STUDENT_SYSTEM, improve=True."""
        import modal

        cls = modal.Cls.from_name("textcraft-build", "Builder")
        self.builder = cls(model=model, think=think) if model or think else cls()
        if isinstance(system, str):
            self.wrap = lambda messages: [{"role": "system", "content": system}, *messages]
        else:
            self.wrap = with_system if system else list
        self.improve = improve
        self.summon = summon  # its system message tells it about summon(), so its requests may have people in them

    def generate(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int) -> dict:
        r = self.builder.generate.remote(self.wrap(messages), n=n, temp=temp, min_p=min_p, max_tokens=max_tokens,
                                         seed=random.randrange(2**31))  # vLLM's default seed repeats builds
        secs = r["gen_seconds"] + r["load_seconds"]
        r["cost_usd"] = round(secs * GPU_PRICE.get(r["gpu"], GPU_PRICE["H100"]), 4)
        return r

    def keep_on(self, on: bool) -> str:
        """Keep one GPU container running (min_containers=1) until turned off, or let it scale to zero."""
        self.builder.update_autoscaler(min_containers=1 if on else 0)
        if on:
            self.builder.warm.spawn()  # start it now rather than at the autoscaler's next pass
            return "GPU kept on (~$4.29/hour on an H100) until /build gpu off"
        return "GPU off; it stops after 2 min idle"

    def warm(self, wait: bool = False) -> str:
        """Start the GPU container (no-op if one is up): in the background, or with wait=True, return once it is ready."""
        if wait:
            self.builder.warm.remote()
            return "GPU ready"
        self.builder.warm.spawn()
        return "starting the GPU (ready in ~2-3 min; it stops after 2 min idle)"

    def stream(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int, accept=None):
        """Yield {"texts", "stream_index", "done"}; candidate 0 is the one shown live."""
        for r in self.builder.generate_stream.remote_gen(self.wrap(messages), n=n, temp=temp, min_p=min_p, max_tokens=max_tokens,
                                                         seed=random.randrange(2**31)):
            r["stream_index"] = 0
            if r["done"]:
                secs = r["gen_seconds"] + r["load_seconds"]
                r["cost_usd"] = round(secs * GPU_PRICE.get(r["gpu"], GPU_PRICE["H100"]), 4)
            yield r


class MLXBackend:
    name = "mlx"

    def __init__(self, path: str) -> None:
        from mlx_lm import load

        self.model, self.tokenizer = load(path)
        self.lock = threading.Lock()  # one generation at a time on the local GPU

    def generate(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int) -> dict:
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(with_system(messages), add_generation_prompt=True,
                                                    enable_thinking=False)
        t0 = time.time()
        with self.lock:
            resp = batch_generate(self.model, self.tokenizer, [prompt] * n, max_tokens=max_tokens,
                                  sampler=make_sampler(temp=temp, min_p=min_p))
        return {"texts": resp.texts, "tokens": [len(self.tokenizer.encode(t)) for t in resp.texts],
                "gen_seconds": time.time() - t0, "cold_start": False, "load_seconds": 0.0, "cost_usd": 0.0}

    def warm(self, wait: bool = False) -> str:
        return "local model is already loaded"

    def keep_on(self, on: bool) -> str:
        return "local model: nothing to keep on"

    def stream(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int, accept=None,
               every: float = 0.3):
        """Candidates one at a time (each streamed live), stopping early at one that `accept` likes."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(with_system(messages), add_generation_prompt=True,
                                                    enable_thinking=False)
        t0, texts, tokens = time.time(), [], []
        with self.lock:
            for i in range(n):
                texts.append("")
                tokens.append(0)
                last = 0.0
                for resp in stream_generate(self.model, self.tokenizer, prompt, max_tokens=max_tokens,
                                            sampler=make_sampler(temp=temp, min_p=min_p)):
                    texts[i] += resp.text
                    tokens[i] += 1
                    if time.time() - last >= every:
                        last = time.time()
                        yield {"texts": list(texts), "tokens": list(tokens), "stream_index": i, "done": False}
                if accept is not None and accept(texts[i]):
                    break
        yield {"texts": texts, "tokens": tokens, "stream_index": len(texts) - 1, "done": True,
               "gen_seconds": time.time() - t0, "cold_start": False, "load_seconds": 0.0, "cost_usd": 0.0}


BUILD_LOG = Path(__file__).resolve().parent / "logs" / "builds.jsonl"
LOG_LOCK = threading.Lock()


def log_build(prompt: str, size: str, model: str, out: dict, improved: str | None = None,
              refine: dict | None = None) -> None:
    """Append one finished build to BUILD_LOG (best effort: a full disk must not fail the build)."""
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": prompt, "improved_prompt": improved,
           "refine_of": refine["prompt"] if refine else None,
           "size": size, "model": model, "ok": out.get("ok"), "error": out.get("error"), "errors": out.get("errors"),
           "notes": out.get("notes"), "program": out.get("program"), "warnings": out.get("warnings"),
           "rounds": out.get("rounds"), "info": out.get("info"), "references": out.get("references")}
    try:
        with LOG_LOCK:
            BUILD_LOG.parent.mkdir(exist_ok=True)
            with BUILD_LOG.open("a") as f:
                f.write(json.dumps(row) + "\n")
    except OSError:
        traceback.print_exc()


def load_env_file(path: Path = Path(__file__).resolve().parent.parent / ".env") -> None:
    """Set KEY=value pairs from the repo's .env that the environment does not already have."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, eq, value = line.strip().removeprefix("export ").partition("=")
        if eq and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def claude_cost(usage) -> float:
    return (usage.input_tokens * CLAUDE_PRICE["input"] + usage.output_tokens * CLAUDE_PRICE["output"]
            + (usage.cache_creation_input_tokens or 0) * CLAUDE_PRICE["cache_write"]
            + (usage.cache_read_input_tokens or 0) * CLAUDE_PRICE["cache_read"]) / 1e6


IMPROVE_MODEL = "z-ai/glm-5.3-flash"  # through OpenRouter (OPENROUTER_API_KEY)


def improve_request(prompt: str, size: str, max_edge: int) -> str:
    """The user turn for the rewriter (also used to rewrite training prompts: prompts.rewrite)."""
    return f"Build request: {prompt}\n\nSize limit: {size} build, at most {max_edge} blocks on every axis."


def clean_rewrite(text: str, prompt: str) -> str:
    """One line of plain text; the original prompt if the model returned nothing usable."""
    text = " ".join((text or "").split()).strip("\"“”")
    return text[:3000] if len(text.split()) >= 8 else prompt


# Word limits of a rewrite by size, as in IMPROVE_SYSTEM. The rewriter does not count well, so a rewrite more
# than REWRITE_SLACK over its limit is asked for again (PromptImprover).
REWRITE_WORDS = {"small": 80, "medium": 100, "large": 130, "xlarge": 140}
REWRITE_SLACK = 1.15


# The rewriter's instructions when the build goes to a model that can place entities with summon() (the teacher):
# the same, with the ban on mobs lifted and a paragraph on people and animals.
IMPROVE_SYSTEM_ENTITIES = IMPROVE_SYSTEM.replace("Do not add mobs, items,", "Do not add monsters, items,") + """

The builder for this request can also place people and animals in the build, beside the blocks: posed figures (armor stands) dressed in armor or in coloured leather clothes and holding items, villagers of any profession, and farm, pet and wild animals. No monsters. Where the request has people or animals in it, or a few would bring the scene to life (a guard at a gate, a smith at an anvil, a shopkeeper behind a stall, sheep in a pen), put them in the request: who or what each one is, where it stands, what it wears and holds, and what it is doing. A handful placed on purpose, not a crowd, and none where they would not belong (a bare mountain, a machine). The build itself is still made of blocks, and a statue asked for as a statue stays blocks. This counts toward the word limit, so give the figures a sentence or two and shorten other details to fit."""
assert IMPROVE_SYSTEM_ENTITIES.count("Do not add monsters, items,") == 1


class PromptImprover:
    """Rewrites a build request into a detailed one ("improve": true) with an open-weight model on OpenRouter.
    Training prompts are rewritten by the same model with the same instructions, so the student sees at
    inference what it was trained on."""

    def __init__(self, model: str = IMPROVE_MODEL) -> None:
        self.model, self.client, self.lock = model, None, threading.Lock()

    def __call__(self, prompt: str, size: str, max_edge: int, entities: bool = False) -> tuple[str, float]:
        """(the rewritten prompt, cost in $); the original prompt if the model returns nothing usable. A rewrite
        well over its size's word limit is asked for again, up to three times; then the shortest is used.
        `entities`: the builder can place people and animals, so the rewrite may describe them."""
        with self.lock:
            if self.client is None:
                import openai

                load_env_file()
                key = os.environ.get("OPENROUTER_API_KEY")
                if not key:
                    raise RuntimeError("OPENROUTER_API_KEY is not set (needed to rewrite prompts)")
                self.client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=3,
                                            timeout=120)
        limit = REWRITE_WORDS.get(size, 140) * REWRITE_SLACK
        best, cost = None, 0.0
        for _ in range(3):
            r = self.client.chat.completions.create(
                model=self.model, max_tokens=4000,
                messages=[{"role": "system", "content": IMPROVE_SYSTEM_ENTITIES if entities else IMPROVE_SYSTEM},
                          {"role": "user", "content": improve_request(prompt, size, max_edge)}],
                extra_body={"reasoning": {"effort": "low"}, "usage": {"include": True}})
            cost += float(getattr(r.usage, "cost", 0.0) or 0.0)
            text = clean_rewrite(r.choices[0].message.content if r.choices else "", prompt)
            if text != prompt and (best is None or len(text.split()) < len(best.split())):
                best = text
            if best is not None and len(best.split()) <= limit:
                break
        return best or prompt, cost


class ClaudeBackend:
    """Claude through the Anthropic API with a system prompt (the teacher's by default). One candidate per try."""

    name = "claude"
    n = 1  # candidates per try, whatever --n says

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 32000,
                 system: str = SYSTEM) -> None:
        import anthropic

        load_env_file()
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens, self.system = model, effort, max_tokens, system

    def _open(self, messages: list[dict]):
        # the system prompt (~the whole DSL reference) is identical across requests, so it is cached;
        # `fallbacks` re-runs a request the model's safety classifiers declined on another model
        return self.client.beta.messages.stream(
            model=self.model, max_tokens=self.max_tokens,
            system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=messages)

    def _done(self, text: str, usage, t0: float, content=None) -> dict:
        """`content` is the reply's content blocks (thinking included), to send back unchanged as the
        assistant turn when the conversation continues (the agent loop)."""
        return {"texts": [text], "tokens": [usage.output_tokens], "stream_index": 0, "done": True,
                "gen_seconds": time.time() - t0, "cold_start": False, "load_seconds": 0.0,
                "cost_usd": round(claude_cost(usage), 4), "content": content}

    def generate(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int) -> dict:
        t0 = time.time()
        with self._open(messages) as s:  # streamed so a long reply cannot hit the HTTP timeout
            final = s.get_final_message()
        return self._done("".join(b.text for b in final.content if b.type == "text"), final.usage, t0, final.content)

    def stream(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int, accept=None,
               every: float = 0.3):
        t0, text, last = time.time(), "", 0.0
        with self._open(messages) as s:
            for chunk in s.text_stream:
                text += chunk
                if time.time() - last >= every:
                    last = time.time()
                    yield {"texts": [text], "tokens": [len(text) // 4], "stream_index": 0, "done": False}
            final = s.get_final_message()
        yield self._done(text, final.usage, t0, final.content)

    def warm(self, wait: bool = False) -> str:
        return "the teacher needs no warm-up"

    def keep_on(self, on: bool) -> str:
        return "the teacher has no GPU to keep on"


BED_DIR = {"north": (0, 0, -1), "south": (0, 0, 1), "east": (1, 0, 0), "west": (-1, 0, 0)}


def add_bed_heads(build: dict) -> dict:
    """The DSL places a bed as its foot block only; add the head half (one block toward `facing`)."""
    palette, blocks = list(build["palette"]), build["blocks"]
    occupied = {(x, y, z) for x, y, z, _ in blocks}
    extra = []
    for x, y, z, i in blocks:
        name, _, props = palette[i].partition("[")
        if not name.endswith("_bed") or "part=head" in props:
            continue
        m = re.search(r"facing=(\w+)", props)
        facing = m.group(1) if m else "north"
        dx, dy, dz = BED_DIR.get(facing, (0, 0, -1))
        head = (x + dx, y + dy, z + dz)
        if head in occupied:
            continue
        state = f"{name}[facing={facing},part=head]"
        if state not in palette:
            palette.append(state)
        extra.append([*head, palette.index(state)])
        occupied.add(head)
    return {"palette": palette, "blocks": blocks + extra}


def notes_of(text: str) -> str:
    """The model's short plan: the reply text before the code block."""
    return text.split("```", 1)[0].strip()[:400]


CODE_START = re.compile(r"```(?:python|py)?[ \t]*\n")
CONTINUATIONS = ("else", "elif", "except", "finally", ")", "]", "}")


def runnable_prefix(text: str) -> tuple[str | None, bool]:
    """The longest prefix of the (possibly unfinished) code block made of complete top-level statements.

    Returns (code, finished); a statement counts as complete once a later line starts at column 0."""
    m = CODE_START.search(text)
    if not m:
        return None, False
    code = text[m.end():]
    if "```" in code:
        return code[:code.index("```")], True
    lines = code.split("\n")[:-1]  # the last line may be half written
    cuts = [k for k in range(1, len(lines)) if lines[k][:1] not in ("", " ", "\t", "#")
            and not lines[k].startswith(CONTINUATIONS)]
    for k in reversed(cuts[-3:]):
        prefix = "\n".join(lines[:k]) + "\n"
        try:
            ast.parse(prefix)
            return prefix, False
        except SyntaxError:
            continue
    return None, False


def block_map(build: dict) -> dict[tuple[int, int, int], str]:
    build = add_bed_heads(build)
    return {(x, y, z): build["palette"][i] for x, y, z, i in build["blocks"]}


def diff(old: dict, new: dict) -> tuple[list, list]:
    """(set, remove) that turn block map `old` into `new`."""
    put = [[*p, st] for p, st in new.items() if old.get(p) != st]
    put.sort(key=lambda b: b[1])  # bottom up
    gone = [list(p) for p in old if p not in new]
    return put, gone


def evaluate(texts: list[str], max_edge: int, base: dict | None = None):
    """Execute each candidate; returns (ran, errors) with ran = [(index, text, prog, result)].

    With `base` (load_base) each candidate is code for a refinement: it runs after the base program, `prog`
    is the two together, and a candidate that leaves the build as it was counts as an error."""
    programs = [extract_program(t) for t in texts]
    grid = grid_of(max_edge)
    if base:
        programs = [p and base["head"] + p for p in programs]
    results = execute_many([p or "" for p in programs], size=grid,
                           time_limit=base["time_limit"] if base else time_limit_of(grid))
    ran, errors = [], []
    for i, (text, prog, res) in enumerate(zip(texts, programs, results)):
        if prog is None or not res["ok"]:
            err = res["error"] if prog else {"type": "NoCode", "message": "no code block"}
            errors.append(f"{err['type']}: {err['message']}"[:200])
            continue
        if not res["build"]["blocks"]:
            errors.append(empty_message(res)[:200])
            continue
        if base and block_map(res["build"]) == base["map"]:
            errors.append("NoChange: the new code changed no blocks")
            continue
        ran.append((i, text, prog, res))
    return ran, errors


def empty_message(res: dict) -> str:
    w = res.get("warnings") or []
    return "Empty: the program placed no blocks" + (f" (every call was skipped, e.g. {w[0]['message']})" if w else "")


def warning_lines(res: dict, limit: int = 12, after: int = 0) -> list[str]:
    """The skipped calls of an executed program, as text for the player, the log or the model. `after`: only
    those past that line (a refinement's new code)."""
    out = []
    for w in [w for w in res.get("warnings") or [] if (w.get("line") or after + 1) > after][:limit]:
        where = f"line {w['line']}: " if w.get("line") else ""
        out.append(f"{where}{w['message']}" + (f" (x{w['count']})" if w.get("count", 1) > 1 else ""))
    return out


def pick(ran: list, prefer: int | None = None):
    """The preferred candidate if it ran, else the first that ran."""
    return next((c for c in ran if c[0] == prefer), ran[0])


EDIT_RE = re.compile(r"^<{5,} *SEARCH[^\n]*\n(.*?)^={5,}[^\n]*\n(.*?)^>{5,} *REPLACE", re.DOTALL | re.MULTILINE)
EDIT_HELP = "Reply with edit blocks (<<<<<<< SEARCH / ======= / >>>>>>> REPLACE) that change only the lines that need it."


def parse_edits(text: str) -> list[tuple[str, str]]:
    """The (search, replace) pairs of a reply's edit blocks, in order."""
    return [(a.rstrip("\n"), b.rstrip("\n")) for a, b in EDIT_RE.findall(text)]


def apply_edits(program: str, edits: list[tuple[str, str]]) -> tuple[str | None, str | None]:
    """Apply the edits in order; returns (new program, None), or (None, why) and then nothing is applied.

    A SEARCH must occur exactly once (compared without trailing spaces); an empty SEARCH appends."""
    lines = [l.rstrip() for l in program.rstrip("\n").split("\n")]
    for k, (search, replace) in enumerate(edits, 1):
        if any(re.match(r"(<{5,}|={5,}|>{5,})", l) for l in (search + "\n" + replace).split("\n")):
            return None, (f"Edit {k} is malformed: a block has exactly one <<<<<<< SEARCH line, one ======= line "
                          f"and one >>>>>>> REPLACE line, and those markers cannot appear inside it. "
                          f"No edit of that reply was applied.")
        new = [l.rstrip() for l in replace.split("\n")] if replace.strip() else []
        if not search.strip():
            lines += new
            continue
        want = [l.rstrip() for l in search.split("\n")]
        hits = [i for i in range(len(lines) - len(want) + 1) if lines[i:i + len(want)] == want]
        if len(hits) != 1:
            why = ("its SEARCH text is not in the current program (it must match exactly, indentation included)"
                   if not hits else f"its SEARCH text matches {len(hits)} places; include more surrounding lines")
            return None, f"Edit {k} could not be applied: {why}. No edit of that reply was applied."
        lines[hits[0]:hits[0] + len(want)] = new
    return "\n".join(lines) + "\n", None


class Builder:
    def __init__(self, backend, n: int, tries: int, temp: float, min_p: float, max_tokens: int,
                 gpu_max_idle: float = 30 * 60, models: dict | None = None, improver=None,
                 agent_rounds: int = 2, renderer=None, references: bool = False, reference_wait: float = 20) -> None:
        """`models` maps a model name other than "default" to a zero-argument function that makes its backend
        (called on first use). `improver(prompt, size, max_edge) -> (prompt, cost)` serves "improve": true.
        `references`: the teacher is shown up to three pictures found by web image search (mc/references.py);
        a search still running after `reference_wait` seconds is dropped and the build goes on without them."""
        self.references, self.reference_wait = references, reference_wait
        self.refs, self.refs_lock = {}, threading.Lock()  # pictures by request text, shared by a batch's builds
        self.backend, self.n, self.tries = backend, n, tries
        self.make, self.made, self.models_lock = models or {}, {}, threading.Lock()
        self.improver = improver
        # agent: revisions after the first program, and build -> PNG bytes of its 5-view sheet
        self.agent_rounds, self.renderer = agent_rounds, renderer
        self.temp, self.min_p, self.max_tokens = temp, min_p, max_tokens
        self.gpu_on, self.gpu_max_idle, self.last_used = False, gpu_max_idle, time.time()
        self.gpu_lock = threading.Lock()
        self.shared, self.shared_lock = {}, threading.Lock()  # rewrites shared by the builds of one batch

    def set_gpu(self, on: bool) -> str:
        with self.gpu_lock:
            msg = self.backend.keep_on(on)
            self.gpu_on, self.last_used = on and self.backend.name == "modal", time.time()
            return msg

    def watchdog(self) -> None:
        """Turn a kept-on GPU off after gpu_max_idle seconds without a build (forgotten /build gpu on)."""
        while True:
            time.sleep(30)
            if self.gpu_on and time.time() - self.last_used > self.gpu_max_idle:
                try:
                    self.set_gpu(False)
                    print(f"[gpu] off after {self.gpu_max_idle / 60:.0f} min without a build", flush=True)
                except Exception:
                    traceback.print_exc()

    def backend_for(self, model: str):
        if model == "default":
            self.last_used = time.time()  # only builds on the default backend keep a kept-on GPU alive
            return self.backend
        with self.models_lock:
            if model not in self.made:
                if model not in self.make:
                    raise RuntimeError(f"this server has no {model} model")
                self.made[model] = self.make[model]()
            return self.made[model]

    def improve(self, prompt: str, size: str, share: str | None = None, entities: bool = False) -> tuple[str, float]:
        """The rewritten prompt and what the rewrite cost. Requests with the same `share` key (the builds of
        one batch) get one rewrite: the first makes it, the others wait for it and pay nothing.
        `entities`: the build goes to a model that can place people and animals (see IMPROVE_SYSTEM_ENTITIES)."""
        if self.improver is None:
            raise RuntimeError("this server has no prompt improver")
        more = {"entities": True} if entities else {}
        if not share:
            return self.improver(prompt.strip(), size, SIZES[size], **more)
        with self.shared_lock:
            slot = self.shared.setdefault((share, prompt.strip(), size, entities), {"lock": threading.Lock()})
            while len(self.shared) > 200:  # oldest first
                self.shared.pop(next(iter(self.shared)))
        with slot["lock"]:
            if "prompt" in slot:
                return slot["prompt"], 0.0
            slot["prompt"], cost = self.improver(prompt.strip(), size, SIZES[size], **more)
            return slot["prompt"], cost

    def reference_content(self, rec: dict, model: str, want: bool = True):
        """The teacher's user turn with web reference pictures in front of the request -> (content, [{"query",
        "url"}], cost in $), or None when pictures are off, the model is not the teacher, or none were found.
        The search runs on the request as the model will get it (the rewritten one after "improve")."""
        if not want or not self.references or model != "teacher" or not os.environ.get("TAVILY_API_KEY"):
            return None
        from mc import references

        with self.refs_lock:
            if len(self.refs) > 32:
                self.refs.clear()
            slot = self.refs.setdefault(rec["prompt"], {"lock": threading.Lock()})
        with slot["lock"]:  # the builds of one batch share one search
            if "refs" not in slot:
                box: dict = {}

                def work() -> None:
                    try:
                        box["out"] = references.find(rec["prompt"])
                    except Exception:  # noqa: BLE001 - the pictures are a help, never a reason to fail the build
                        traceback.print_exc()

                t = threading.Thread(target=work, daemon=True)
                t.start()
                t.join(self.reference_wait)
                slot["refs"], _, slot["cost"] = box.get("out") or ([], [], 0.0)
                cost = slot["cost"]
            else:
                cost = 0.0
        if not slot["refs"]:
            return None
        from mc import references as R

        return (R.blocks(slot["refs"], request_text(rec)),
                [{"query": x["query"], "url": x["url"]} for x in slot["refs"]], cost)

    def build(self, prompt: str, size: str, model: str = "default", improve: bool = False,
              refine: dict | None = None, animate: bool = False, share: str | None = None,
              references: bool = False) -> dict:
        if refine:  # one pass on top of the earlier program: no prompt rewrite, no review loop
            model, improve = "teacher" if model == "agent" else model, False
        animate = animate and not refine
        if animate and model == "agent":  # the review loop looks at still renders: animate with the teacher
            model = "teacher"
        if model == "agent":  # the same loop as when streaming; return what its final event describes
            events = list(self.agent_stream(prompt, size, improve=improve, share=share))
            final, improved = events[-1], next((e["prompt"] for e in events if e["type"] == "prompt"), None)
            out = {k: v for k, v in final.items() if k not in ("type", "set", "remove", "_build")}
            return {**out, **(final.get("_build") or {}), **({"improved_prompt": improved} if improved else {})}
        backend = self.backend_for(model)
        n = getattr(backend, "n", self.n)
        improve = (improve or getattr(backend, "improve", False)) and not refine and self.improver is not None
        size = size if size in SIZES else DEFAULT_SIZE
        summon = getattr(backend, "summon", False)  # a student whose system message tells it about summon()
        rec = {"prompt": prompt.strip(), "size": size, "max_edge": SIZES[size], "animate": animate,
               "entities": model == "teacher" or summon, "summon_in_system": summon}
        base = load_base(refine, rec["prompt"], grid_of(rec["max_edge"])) if refine else None
        messages = [{"role": "user", "content": refine_text(rec, base) if base else request_text(rec)}]
        t0, cost, cold, tried, errors = time.time(), 0.0, False, 0, []
        gen = load = 0.0
        extra = {}
        if improve:
            rec["prompt"], cost = self.improve(prompt, size, share, rec["entities"])
            messages = [{"role": "user", "content": request_text(rec)}]
            extra = {"improved_prompt": rec["prompt"]}
        found = None if base else self.reference_content(rec, model, references)
        if found:
            messages, extra, cost = [{"role": "user", "content": found[0]}], {**extra, "references": found[1]}, cost + found[2]
        for _ in range(self.tries):
            r = backend.generate(messages, n, self.temp, self.min_p, self.max_tokens)
            cost += r.get("cost_usd", 0.0)
            cold |= r.get("cold_start", False)
            gen, load = gen + r["gen_seconds"], load + r.get("load_seconds", 0.0)
            ran, errs = evaluate(r["texts"], rec["max_edge"], base)
            tried += len(r["texts"])
            errors += errs
            if ran:
                _, text, prog, res = pick(ran)
                build = add_bed_heads(res["build"])
                return {"ok": True, **build, "notes": notes_of(text), "program": prog, **extra,
                        **({"animation": res["animation"]} if res.get("animation") else {}),
                        **({"entities": res["entities"]} if res.get("entities") else {}),
                        "warnings": warning_lines(res, after=base["lines"] if base else 0),
                        "info": self._info(backend, model, size, build, tried, t0, cold, load, gen, cost, res,
                                           base)}
        return {"ok": False, "error": f"no program ran in {tried} tries", "errors": errors[-5:], **extra,
                "info": {"seconds": round(time.time() - t0, 1), "cost_usd": round(cost, 4)}}

    def build_batch(self, items: list[dict], workers: int = 16) -> list[dict]:
        """Run build(**item) for every item at the same time (at most `workers` at once) and return the replies
        in order. A build that raises becomes {"ok": False, "error": ...}; the others are not affected."""
        def one(item: dict) -> dict:
            try:
                return self.build(**item)
            except Exception as e:  # noqa: BLE001 - one failed build must not lose the batch
                traceback.print_exc()
                return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}

        with ThreadPoolExecutor(max(1, min(workers, len(items)))) as pool:
            return list(pool.map(one, items))

    def _info(self, backend, model, size, build, tried, t0, cold, load, gen, cost, res=None,
              base=None) -> dict:
        blocks = build["blocks"]
        bbox = [max(b[k] for b in blocks) - min(b[k] for b in blocks) + 1 for k in range(3)] if blocks else []
        return {"size": size, "blocks": len(blocks), "bbox": bbox,
                "candidates_tried": tried, "seconds": round(time.time() - t0, 1),
                "cold_start": cold, "model_load_seconds": round(load, 1), "generate_seconds": round(gen, 1),
                "cost_usd": round(cost, 4), "backend": backend.name, "model": model,
                # a refinement counts the calls its new code had skipped, not the earlier program's again
                "warnings": max(0, (res or {}).get("stats", {}).get("warnings", 0) - (base or {}).get("warnings", 0)),
                **({"frames": res["stats"]["frames"], "animated_blocks": res["stats"]["animated_blocks"]}
                   if res and res.get("animation") else {}),
                **({"entities": len(res["entities"])} if res and res.get("entities") else {}),
                **({"refined": True} if base else {})}

    def build_stream(self, prompt: str, size: str, min_interval: float = 0.4, model: str = "default",
                     improve: bool = False, refine: dict | None = None, animate: bool = False,
                     share: str | None = None, references: bool = False):
        """Yield the /build/stream events (see the module docstring)."""
        if refine:
            model, improve = "teacher" if model == "agent" else model, False
        animate = animate and not refine
        if animate and model == "agent":
            model = "teacher"
        if model == "agent":
            yield from self.agent_stream(prompt, size, min_interval, improve, share)
            return
        backend = self.backend_for(model)
        n = getattr(backend, "n", self.n)
        improve = (improve or getattr(backend, "improve", False)) and not refine and self.improver is not None
        size = size if size in SIZES else DEFAULT_SIZE
        summon = getattr(backend, "summon", False)  # a student whose system message tells it about summon()
        rec = {"prompt": prompt.strip(), "size": size, "max_edge": SIZES[size], "animate": animate,
               "entities": model == "teacher" or summon, "summon_in_system": summon}
        grid = grid_of(rec["max_edge"])
        base = load_base(refine, rec["prompt"], grid) if refine else None
        messages = [{"role": "user", "content": refine_text(rec, base) if base else request_text(rec)}]
        head, limit = (base["head"], base["time_limit"]) if base else ("", time_limit_of(grid))
        yield {"type": "start", "size": size, "max_edge": rec["max_edge"], "grid": grid, "backend": backend.name}
        t0, cost, cold, tried, errors = time.time(), 0.0, False, 0, []
        gen = load = 0.0
        sent: dict = dict(base["map"]) if base else {}  # what the client has now
        if improve:
            rec["prompt"], cost = self.improve(prompt, size, share, rec["entities"])
            messages = [{"role": "user", "content": request_text(rec)}]
            yield {"type": "prompt", "prompt": rec["prompt"]}
        refs = None
        if not base and references and self.references and model == "teacher":
            yield {"type": "note", "text": "searching the web for reference pictures..."}
            found = self.reference_content(rec, model)
            if found:
                messages, refs, cost = [{"role": "user", "content": found[0]}], found[1], cost + found[2]
            if refs:  # the mod lists them in chat, each with a link that opens the picture
                yield {"type": "references", "items": refs}
            else:
                yield {"type": "note", "text": "no reference pictures found; building from the text alone"}

        def accept(text: str) -> bool:  # MLX: stop sampling at the first candidate that runs
            ran, _ = evaluate([text], rec["max_edge"], base)
            return bool(ran)

        announced = False
        for _ in range(self.tries):
            shown, last_exec, last_note, r = "", 0.0, 0.0, None
            for r in backend.stream(messages, n, self.temp, self.min_p, self.max_tokens, accept=accept):
                if not announced:  # the model is generating: after a cold start, say the GPU is up
                    announced = True
                    if time.time() - t0 > 5 and backend.name != "claude":  # Claude's wait is thinking, not a GPU
                        yield {"type": "ready", "seconds": round(time.time() - t0, 1)}
                if r["done"]:
                    break
                idx = r["stream_index"]
                text = r["texts"][idx] if idx < len(r["texts"]) else ""
                ntok = r["tokens"][idx] if idx < len(r["tokens"]) else 0
                prefix, _ = runnable_prefix(text)
                if prefix and prefix != shown and time.time() - last_exec >= min_interval:
                    last_exec, shown = time.time(), prefix
                    res = execute(head + prefix, size=grid, time_limit=limit)
                    if res["ok"]:
                        new = block_map(res["build"])
                        put, gone = diff(sent, new)
                        if put or gone:
                            sent, last_note = new, time.time()
                            yield {"type": "blocks", "set": put, "remove": gone, "tokens": ntok}
                if time.time() - last_note >= 3:
                    last_note = time.time()
                    yield {"type": "progress", "tokens": ntok}
            cost += r.get("cost_usd", 0.0)
            cold |= r.get("cold_start", False)
            gen, load = gen + r.get("gen_seconds", 0.0), load + r.get("load_seconds", 0.0)
            ran, errs = evaluate(r["texts"], rec["max_edge"], base)
            tried += len(r["texts"])
            errors += errs
            if ran:
                _, text, prog, res = pick(ran, prefer=r["stream_index"])
                build = add_bed_heads(res["build"])
                put, gone = diff(sent, block_map(res["build"]))
                yield {"type": "final", "ok": True, "set": put, "remove": gone, "notes": notes_of(text),
                       "program": prog, "warnings": warning_lines(res, after=base["lines"] if base else 0),
                       **({"references": refs} if refs else {}),
                       **({"animation": res["animation"]} if res.get("animation") else {}),
                        **({"entities": res["entities"]} if res.get("entities") else {}),
                       "info": self._info(backend, model, size, build, tried, t0, cold, load, gen, cost, res,
                                          base)}
                return
        put, gone = diff(sent, base["map"] if base else {})  # back to nothing, or to the build being refined
        yield {"type": "final", "ok": False, "error": f"no program ran in {tried} tries", "errors": errors[-5:],
               "set": put, "remove": gone,
               "info": {"seconds": round(time.time() - t0, 1), "cost_usd": round(cost, 4)}}

    def agent_stream(self, prompt: str, size: str, min_interval: float = 0.4, improve: bool = False,
                     share: str | None = None):
        """The review loop ("model": "agent") as /build/stream events.

        Round 0 writes a program (streamed in live). Each later round shows the model a render of the current
        build and the skipped calls, and it replies with edits (SEARCH/REPLACE blocks, apply_edits) to the
        current program, or DONE. The current program is the model's last one with every edit applied, also
        when it failed, so a fix is an edit too. A reply whose edits do not apply, whose program fails, or
        that has neither, gets the error back instead of a render. The build kept is the
        last program that ran; the final event carries "rounds" (one entry per reply, for the log) and
        "_build" (palette + blocks, for the non-streaming endpoint). Neither is sent to the client."""
        backend = self.backend_for("agent")
        size = size if size in SIZES else DEFAULT_SIZE
        rec = {"prompt": prompt.strip(), "size": size, "max_edge": SIZES[size]}
        grid = grid_of(rec["max_edge"])
        yield {"type": "start", "size": size, "max_edge": rec["max_edge"], "grid": grid, "backend": backend.name}
        t0, cost, gen, tried, errors = time.time(), 0.0, 0.0, 0, []
        sent: dict = {}
        if improve:
            rec["prompt"], cost = self.improve(prompt, size, share)
            yield {"type": "prompt", "prompt": rec["prompt"]}
        messages = [{"role": "user", "content": request_text(rec)}]
        best, rounds, stamp = None, [], time.strftime("%Y%m%d-%H%M%S")
        current = None  # the program edits apply to
        for rnd in range(self.agent_rounds + 1):
            shown, last_exec, last_note, r = "", 0.0, time.time(), None
            for r in backend.stream(messages, 1, self.temp, self.min_p, self.max_tokens):
                if r["done"]:
                    break
                text, ntok = r["texts"][0], r["tokens"][0]
                prefix, _ = runnable_prefix(text)
                # only the first program is shown while it is written: a revision would first tear the build
                # down to its opening statements, so it is applied in one step once it is complete
                if rnd == 0 and prefix and prefix != shown and time.time() - last_exec >= min_interval:
                    last_exec, shown = time.time(), prefix
                    res = execute(prefix, size=grid, time_limit=time_limit_of(grid))
                    if res["ok"]:
                        new = block_map(res["build"])
                        put, gone = diff(sent, new)
                        if put or gone:
                            sent, last_note = new, time.time()
                            yield {"type": "blocks", "set": put, "remove": gone, "tokens": ntok}
                if time.time() - last_note >= 3:
                    last_note = time.time()
                    yield {"type": "progress", "tokens": ntok}
            cost, gen = cost + r.get("cost_usd", 0.0), gen + r.get("gen_seconds", 0.0)
            text = r["texts"][0]
            messages.append({"role": "assistant", "content": r.get("content") or text})
            last, edits, problem = rnd == self.agent_rounds, parse_edits(text) if current else [], None
            if edits:
                prog, problem = apply_edits(current, edits)
            else:
                prog = extract_program(text)  # the first program (or, against the instructions, a full rewrite)
            entry = {"round": rnd, "program": prog, "ok": False, **({"edits": len(edits)} if edits else {})}
            rounds.append(entry)
            current = prog or current
            if problem:
                entry["error"] = {"type": "EditError", "message": problem}
                errors.append(f"EditError: {problem}"[:200])
                feedback = f"{problem} {EDIT_HELP}"
            elif prog is None:
                if best is not None:  # DONE: the model is satisfied with the current build
                    entry["done"] = True
                    yield {"type": "note", "text": "The model is satisfied with the build."}
                    break
                feedback = "Your reply had no ```python code block. Reply with the complete program in one ```python block."
                errors.append("NoCode: no code block")
            else:
                tried += 1
                res = execute(prog, size=grid, time_limit=time_limit_of(grid))
                entry["warnings"] = warning_lines(res)
                if not res["ok"]:
                    entry["error"] = res["error"]
                    errors.append(f"{res['error']['type']}: {res['error']['message']}"[:200])
                    where = f" on line {res['error']['line']}" if res["error"].get("line") else ""
                    feedback = (f"The program failed: {res['error']['type']}{where}: {res['error']['message']}\n"
                                f"Fix it. {EDIT_HELP}")
                    if best is not None and not last:
                        yield {"type": "note", "text": f"The revision failed ({res['error']['type']}); asking for a fix."}
                elif not res["build"]["blocks"]:
                    errors.append(empty_message(res)[:200])
                    feedback = f"{empty_message(res)}. Fix it. {EDIT_HELP}"
                else:
                    best, entry["ok"] = (text, prog, res), True
                    put, gone = diff(sent, block_map(res["build"]))
                    if put or gone:
                        sent = block_map(res["build"])
                        yield {"type": "blocks", "set": put, "remove": gone, "tokens": r["tokens"][0]}
                    if last:
                        break
                    yield {"type": "note", "text": f"Review {rnd + 1} of {self.agent_rounds}: the model is looking at "
                                                   f"renders of the build."}
                    keep = BUILD_LOG.parent / "renders" / f"{stamp}-round{rnd}.png"
                    image = self.renderer(add_bed_heads(res["build"]), keep)
                    entry["render"] = str(keep)
                    notes = warning_lines(res)
                    told = ["These are renders of the build your program produced: four corner views and a top-down view."]
                    if notes:
                        told.append("Calls that were skipped as invalid:\n" + "\n".join(f"- {n}" for n in notes))
                    told.append("Name the two or three weakest things you see, then fix them with edit blocks. Change "
                                "only the lines that need it; do not resend the program." if rnd == 0 else
                                "Reply with more edit blocks, or exactly DONE.")
                    feedback = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                             "data": base64.standard_b64encode(image).decode()}},
                                {"type": "text", "text": "\n\n".join(told)}]
            if last:
                break
            messages.append({"role": "user", "content": feedback})
        if best is None:
            yield {"type": "final", "ok": False, "error": f"no program ran in {tried} tries", "errors": errors[-5:],
                   "remove": [list(p) for p in sent], "rounds": rounds,
                   "info": {"seconds": round(time.time() - t0, 1), "cost_usd": round(cost, 4)}}
            return
        text, prog, res = best
        build = add_bed_heads(res["build"])
        put, gone = diff(sent, block_map(res["build"]))  # back to the kept build if a later revision failed
        info = self._info(backend, "agent", size, build, tried, t0, False, 0.0, gen, cost, res)
        info["rounds"] = len(rounds)
        yield {"type": "final", "ok": True, "set": put, "remove": gone, "notes": notes_of(text), "program": prog,
               "warnings": warning_lines(res), "info": info, "rounds": rounds, "_build": build}


MAX_BATCH = 64  # builds per /build/batch call


def parse_request(req, defaults: dict | None = None) -> dict:
    """The fields of one build request -> Builder.build's arguments. Raises ValueError with the message for
    the caller. `defaults` (a batch's top-level fields) fill in what the request leaves out."""
    if isinstance(req, str):
        req = {"prompt": req}
    if not isinstance(req, dict):
        raise ValueError("a request is an object with a \"prompt\", or a prompt string")
    req = {**(defaults or {}), **req}
    prompt = str(req.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("empty prompt")
    model = str(req.get("model") or "default").lower()
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}: use one of {', '.join(MODELS)}")
    refine = req.get("refine")
    if refine is not None:
        if not isinstance(refine, dict) or not str(refine.get("program") or "").strip():
            raise ValueError('"refine" needs the "program" of the build to refine')
        refine = {"program": str(refine["program"]), "prompt": str(refine.get("prompt") or "").strip()[:1000]}
    return {"prompt": prompt[:1000], "size": str(req.get("size", DEFAULT_SIZE)).lower(), "model": model,
            "improve": bool(req.get("improve")), "refine": refine, "animate": bool(req.get("animate")),
            "share": str(req["batch"])[:80] if req.get("batch") else None, "references": bool(req.get("references"))}


def make_handler(builder: Builder):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # chunked responses for /build/stream

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send(200, {"ok": True, "backend": builder.backend.name, "gpu_on": builder.gpu_on,
                                 "models": list(MODELS)})
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def _chunk(self, obj: dict) -> None:
            data = (json.dumps(obj) + "\n").encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def _stream(self, prompt: str, size: str, model: str, improve: bool, refine: dict | None,
                    animate: bool = False, share: str | None = None, references: bool = False) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            improved = None
            try:
                for ev in builder.build_stream(prompt, size, model=model, improve=improve, refine=refine,
                                               animate=animate, share=share, references=references):
                    self._chunk({k: v for k, v in ev.items() if k not in ("_build", "rounds")})
                    if ev["type"] == "prompt":
                        improved = ev["prompt"]
                    if ev["type"] == "final":
                        log_build(prompt, size, model, ev, improved, refine)
                        print(f"[stream] -> ok={ev['ok']} {json.dumps(ev.get('info'))}", flush=True)
            except (BrokenPipeError, ConnectionResetError):
                print("[stream] client went away", flush=True)
                return
            except Exception as e:
                traceback.print_exc()
                self._chunk({"type": "final", "ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _batch(self, raw: bytes) -> None:
            try:
                try:
                    body = json.loads(raw or b"{}")
                    if not isinstance(body, dict) or not isinstance(body.get("requests"), list) or not body["requests"]:
                        raise ValueError('"requests" must be a non-empty list')
                    defaults = {k: body[k] for k in ("size", "model", "improve") if k in body}
                    items, where = [], []
                    for i, req in enumerate(body["requests"]):
                        try:
                            args = parse_request(req, defaults)
                            k = int((req.get("samples") if isinstance(req, dict) else None) or body.get("samples") or 1)
                        except (ValueError, TypeError) as e:
                            raise ValueError(f"request {i}: {e}") from None
                        if k < 1:
                            raise ValueError(f"request {i}: \"samples\" must be at least 1")
                        if k > 1 and not args["share"]:  # the samples of one request share a prompt rewrite
                            args["share"] = uuid.uuid4().hex
                        items += [args] * k
                        where += [(i, j) for j in range(k)]
                    if len(items) > MAX_BATCH:
                        raise ValueError(f"{len(items)} builds asked for; at most {MAX_BATCH} per call")
                except ValueError as e:
                    return self._send(400, {"ok": False, "error": str(e)})
                t0 = time.time()
                print(f"[batch] {len(items)} builds from {len(body['requests'])} requests", flush=True)
                results = []
                for (i, j), args, out in zip(where, items, builder.build_batch(items)):
                    log_build(args["prompt"], args["size"], args["model"], out, out.get("improved_prompt"),
                              args["refine"])
                    out.pop("rounds", None)
                    results.append({"index": i, "sample": j, "prompt": args["prompt"], **out})
                info = {"builds": len(results), "ran": sum(bool(r["ok"]) for r in results),
                        "seconds": round(time.time() - t0, 1),
                        "cost_usd": round(sum((r.get("info") or {}).get("cost_usd", 0.0) for r in results), 4)}
                print(f"[batch] -> {json.dumps(info)}", flush=True)
                self._send(200, {"ok": True, "results": results, "info": info})
            except Exception as e:
                traceback.print_exc()
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]})

        def do_POST(self) -> None:
            path = self.path.rstrip("/")
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))  # always drain (keep-alive)
            if path == "/warm":
                try:
                    t0 = time.time()
                    msg = builder.backend.warm(wait=bool(json.loads(raw or b"{}").get("wait")))
                    secs = round(time.time() - t0, 1)
                    print(f"[warm] {msg} ({secs}s)", flush=True)
                    return self._send(200, {"ok": True, "backend": builder.backend.name, "message": msg,
                                            "seconds": secs})
                except Exception as e:
                    traceback.print_exc()
                    return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
            if path == "/gpu":
                try:
                    on = bool(json.loads(raw or b"{}").get("on"))
                    msg = builder.set_gpu(on)
                    print(f"[gpu] {msg}", flush=True)
                    return self._send(200, {"ok": True, "on": builder.gpu_on, "message": msg})
                except Exception as e:
                    traceback.print_exc()
                    return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
            if path == "/build/batch":
                return self._batch(raw)
            if path not in ("/build", "/build/stream"):
                return self._send(404, {"ok": False, "error": "not found"})
            try:
                try:
                    args = parse_request(json.loads(raw or b"{}"))
                except ValueError as e:  # includes malformed JSON
                    return self._send(400, {"ok": False, "error": str(e)})
                prompt, size, model, improve, refine, animate, share = (
                    args[k] for k in ("prompt", "size", "model", "improve", "refine", "animate", "share"))
                print(f"[build{'/stream' if path.endswith('stream') else ''}] {size}, {model} model"
                      f"{', improved prompt' if improve and not refine else ''}"
                      f"{', animated' if animate and not refine else ''}"
                      f"{', refining ' + repr(refine['prompt']) if refine else ''}: {prompt}", flush=True)
                if path == "/build/stream":
                    return self._stream(prompt, size, model, improve, refine, animate, share, args["references"])
                out = builder.build(prompt, size, model, improve, refine, animate, share, args["references"])
                log_build(prompt, size, model, out, out.get("improved_prompt"), refine)
                out.pop("rounds", None)
                print(f"[build] -> ok={out['ok']} {json.dumps(out.get('info'))}", flush=True)
                self._send(200, out)
            except Exception as e:  # report to the player instead of dropping the connection
                traceback.print_exc()
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]})

        def log_message(self, fmt, *args) -> None:
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--backend", choices=["modal", "mlx"], default="modal")
    ap.add_argument("--mlx-model", help="local MLX model dir (for --backend mlx)")
    ap.add_argument("--n", type=int, default=1,
                    help="candidates sampled per try (in parallel; with more than one, the first that passes "
                         "them that ran is kept, unless the one you watched ran too)")
    ap.add_argument("--tries", type=int, default=2, help="batches before giving up")
    ap.add_argument("--temp", type=float, default=0.7,
                    help="sampling temperature for the students (the teacher does not use it)")
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--max-tokens", type=int, default=12288,
                    help="reply length limit; the base model often needs more than 6,000 to finish a program")
    ap.add_argument("--gpu-max-idle", type=float, default=30,
                    help="minutes without a build before a kept-on GPU (POST /gpu) is turned off")
    ap.add_argument("--default-model", default="checkpoints/xl_r2_pos",
                    help='the distilled Ministral student for "model": "default": a checkpoint dir on the Modal '
                         'volume (Modal backend only; with --backend mlx the default is the MLX model)')
    ap.add_argument("--no-references", dest="references", action="store_false",
                    help='never show the teacher web reference pictures, even for a request with "references": true '
                         '(up to three, one per image search; needs TAVILY_API_KEY)')
    ap.add_argument("--sft-model", default="checkpoints/sft_v3_r2",
                    help='the distilled Qwen student for "model": "sft": a checkpoint dir on the Modal volume')
    ap.add_argument("--teacher-model", default="claude-opus-5-5",
                    help='Claude model for "model": "teacher" requests and for "improve": true')
    ap.add_argument("--improve-model", default=IMPROVE_MODEL,
                    help="OpenRouter model that rewrites prompts for \"improve\"")
    ap.add_argument("--teacher-effort", default="low", choices=["low", "medium", "high", "xhigh", "max"],
                    help="how much the teacher thinks before writing: higher is slower to the first block")
    ap.add_argument("--agent-rounds", type=int, default=2,
                    help='"model": "agent": how many times the model may revise its build after seeing renders')
    args = ap.parse_args()

    if args.backend == "mlx":
        if not args.mlx_model:
            ap.error("--backend mlx needs --mlx-model")
        backend = MLXBackend(args.mlx_model)
    else:
        backend = ModalBackend(args.default_model, system=STUDENT_SYSTEM, improve=True, summon=True)
    builder = Builder(backend, args.n, args.tries, args.temp, args.min_p, args.max_tokens, args.gpu_max_idle * 60,
                      models={"base": (lambda: backend) if args.backend == "mlx" else ModalBackend,
                              "sft": lambda: ModalBackend(args.sft_model, think=True, system=False, improve=True),
                              "teacher": lambda: ClaudeBackend(args.teacher_model, args.teacher_effort),
                              "agent": lambda: ClaudeBackend(args.teacher_model, args.teacher_effort,
                                                             system=AGENT_SYSTEM)},
                      improver=PromptImprover(args.improve_model), agent_rounds=args.agent_rounds,
                      renderer=render_sheet, references=args.references)
    if backend.name == "modal":  # a kept-on GPU from before a restart would have no watchdog: reset it
        builder.set_gpu(False)
        threading.Thread(target=builder.watchdog, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(builder))
    print(f"textcraft build server ({backend.name}) on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
