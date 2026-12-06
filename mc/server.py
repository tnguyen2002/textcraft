"""Local build server for the Minecraft /build command.

POST /build {"prompt": "a small stone watchtower", "size": "small|medium|large",
             "model": "default|teacher|mcbench", "improve": false}
     "model" is optional: "default" is the trained model on the server's backend; "teacher" is Claude
     (Opus 5.5 unless --teacher-model says otherwise) through the Anthropic API, writing the textcraft DSL;
     "mcbench" is the same Claude model restricted to MC-Bench's two functions, safeSetBlock and safeFill
     (dsl/mcbench.py), to compare the two-tool setup with the DSL.
     "improve": true first has Claude rewrite the prompt into a more detailed build request (same subject,
     with concrete form, materials and features); the build is made from the rewritten prompt, which is
     returned as "improved_prompt" (and as a {"type": "prompt"} event when streaming).
  -> {"ok": true, "palette": ["stone_bricks", "oak_stairs[facing=east,half=bottom]", ...],
      "blocks": [[x, y, z, palette_index], ...], "notes": ..., "program": ..., "info": {...}}
     Coordinates follow dsl/spec.md: +x east, +z south, +y up, y = 0 is the first layer above the ground.
POST /build/stream (same body) -> newline-delimited JSON events, sent while the model writes the program:
  {"type": "start", "size": ..., "max_edge": ..., "backend": ...}
  {"type": "prompt", "prompt": ...}   only with "improve": true: the rewritten prompt the build is made from
  {"type": "ready", "seconds": ...}   only after a wait (cold start): the model has started writing
  {"type": "blocks", "set": [[x, y, z, "blockstate"], ...], "remove": [[x, y, z], ...], "tokens": n}
     diffs against everything sent so far: each finished top-level statement of the program-so-far is
     executed in the sandbox and the change in the build is sent
  {"type": "final", "ok": true, "set": [...], "remove": [...], "info": {...}, "notes": ...}
     the last diff, to the chosen candidate (usually the streamed one), or {"type": "final", "ok": false, ...}
POST /gpu {"on": true|false} -> keep one GPU container running until turned off (or until --gpu-max-idle
  minutes pass without a build), or let it scale to zero again
POST /warm {"wait": false} -> starts the model's GPU container in the background (the mod calls it when you join
  a world); with "wait": true it returns once the GPU is ready
GET /health -> {"ok": true, "backend": ...}

Every finished build (prompt, model, the program the model wrote, stats) is appended to mc/logs/builds.jsonl,
so the code behind a build can be read afterwards: `tail -1 mc/logs/builds.jsonl | jq -r .program`.

Each request formats the prompt exactly like training (programs.generate.user_message, thinking off, no
system prompt), samples n candidate programs in one batch, executes them in the DSL sandbox, and returns
the first that passes the quality filters (filters.check_build), else the first that ran. If none ran it
samples another batch, up to --tries batches.

Backends:
    modal  the deployed Modal app (mc/modal_app.py, `uv run modal deploy mc/modal_app.py`), default
    mlx    a local MLX copy of the checkpoint on Apple Silicon (--mlx-model path; see README)
    claude used only for requests with "model": "teacher" or "mcbench", whichever backend the server runs.
           The teacher gets the teacher system prompt (programs.generate.SYSTEM: instructions + dsl/spec.md);
           mcbench gets the same instructions with the two-function reference (dsl.mcbench.SPEC). Both write
           one candidate per try. Needs Anthropic credentials (ANTHROPIC_API_KEY in the environment or in the
           repo's .env).

    uv run python -m mc.server                      # Modal backend on http://127.0.0.1:8765
    uv run python -m mc.server --backend mlx --mlx-model ~/textcraft-models/dpo_r3-mlx
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import threading
import time
import traceback
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dsl import execute, execute_many
from filters import check_build
from dsl.mcbench import SPEC as MCBENCH_SPEC
from programs.generate import SPEC, SYSTEM, extract_program, user_message

# update_autoscaler is deprecated for Functions, but Cls instances (modal 1.7) have no .autoscaler yet
warnings.filterwarnings("ignore", message=".*update_autoscaler.*")

SIZES = {"small": 16, "medium": 32, "large": 64}
MODELS = ("default", "teacher", "mcbench")
API = {"mcbench": "mcbench"}  # which functions a model's programs may call (dsl.execute's api); others: the DSL
# the teacher's instructions with the two-function reference in place of the DSL's
MCBENCH_SYSTEM = (SYSTEM.replace(SPEC, MCBENCH_SPEC)
                  .replace("long lists of place() calls", "long lists of safeSetBlock() calls")
                  .replace("Keep the program under ~200 lines.", "Keep the program under ~300 lines."))
assert "safeFill" in MCBENCH_SYSTEM and "roof_gable" not in MCBENCH_SYSTEM and "place()" not in MCBENCH_SYSTEM
IMPROVE_SYSTEM = """You rewrite a player's short Minecraft build request into a more detailed one for a model that writes the build as a program.

Keep the player's subject, style and every detail they gave. Add what a builder would need to decide: the overall form and proportions, the main materials as real Minecraft blocks (a small harmonious palette), the roof or top, openings, and a few distinctive exterior details. Do not add redstone, mobs, items, interiors the size cannot hold, terrain, or anything that contradicts the request.

The build must fit the size limit given with the request, so scale the detail to it: a few features for a small build, more for a large one.

Reply with only the rewritten request: one paragraph, two to four sentences, at most 90 words, written as a description of the build (no preamble, no list, no quotes)."""
# Claude Opus 5.5 prices in $ per million tokens (Dec 2026); only for the cost estimate in replies
CLAUDE_PRICE = {"input": 4.0, "cache_write": 5.0, "cache_read": 0.2, "output": 20.0}
# Modal on-demand GPU prices in $/s (modal.com/pricing, Dec 2026); only for the cost estimate in replies
GPU_PRICE = {"H100": 0.001192, "H200": 0.001386, "A100-80GB": 0.000747, "L40S": 0.000553, "A10": 0.000275,
             "L4": 0.000206, "B200": 0.002081}


class ModalBackend:
    name = "modal"

    def __init__(self) -> None:
        import modal

        self.builder = modal.Cls.from_name("textcraft-build", "Builder")()

    def generate(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int) -> dict:
        r = self.builder.generate.remote(messages, n=n, temp=temp, min_p=min_p, max_tokens=max_tokens,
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
        for r in self.builder.generate_stream.remote_gen(messages, n=n, temp=temp, min_p=min_p, max_tokens=max_tokens,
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

        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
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

        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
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


def log_build(prompt: str, size: str, model: str, out: dict, improved: str | None = None) -> None:
    """Append one finished build to BUILD_LOG (best effort: a full disk must not fail the build)."""
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": prompt, "improved_prompt": improved,
           "size": size, "model": model, "ok": out.get("ok"), "error": out.get("error"), "errors": out.get("errors"),
           "notes": out.get("notes"), "program": out.get("program"), "info": out.get("info")}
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


class PromptImprover:
    """Rewrites a build request into a more detailed one with Claude ("improve": true)."""

    def __init__(self, model: str = "claude-opus-5-5") -> None:
        self.model, self.client, self.lock = model, None, threading.Lock()

    def __call__(self, prompt: str, size: str, max_edge: int) -> tuple[str, float]:
        """(the rewritten prompt, cost in $); the original prompt if the model returns nothing usable."""
        with self.lock:
            if self.client is None:
                import anthropic

                load_env_file()
                self.client = anthropic.Anthropic()
        r = self.client.beta.messages.create(
            model=self.model, max_tokens=4000, system=IMPROVE_SYSTEM,
            output_config={"effort": "low"},  # a short rewrite: keep the wait before the build small
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": f"Build request: {prompt}\n\nSize limit: {size} build, at most "
                                                  f"{max_edge} blocks on every axis."}])
        text = " ".join("".join(b.text for b in r.content if b.type == "text").split())
        if r.stop_reason == "refusal" or not text:
            text = prompt
        return text[:1000], claude_cost(r.usage)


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

    def _done(self, text: str, usage, t0: float) -> dict:
        return {"texts": [text], "tokens": [usage.output_tokens], "stream_index": 0, "done": True,
                "gen_seconds": time.time() - t0, "cold_start": False, "load_seconds": 0.0,
                "cost_usd": round(claude_cost(usage), 4)}

    def generate(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int) -> dict:
        t0 = time.time()
        with self._open(messages) as s:  # streamed so a long reply cannot hit the HTTP timeout
            final = s.get_final_message()
        return self._done("".join(b.text for b in final.content if b.type == "text"), final.usage, t0)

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
        yield self._done(text, final.usage, t0)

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


def evaluate(texts: list[str], max_edge: int, api: str = "dsl"):
    """Execute each candidate; returns (ran, errors) with ran = [(index, passed, text, prog, result, check)]."""
    programs = [extract_program(t) for t in texts]
    results = execute_many([p or "" for p in programs], api=api)
    ran, errors = [], []
    for i, (text, prog, res) in enumerate(zip(texts, programs, results)):
        if prog is None or not res["ok"]:
            err = res["error"] if prog else {"type": "NoCode", "message": "no code block"}
            errors.append(f"{err['type']}: {err['message']}"[:200])
            continue
        chk = check_build(res["build"], max_edge, res["stats"].get("clipped", 0))
        ran.append((i, chk["pass"], text, prog, res, chk))
    return ran, errors


def pick(ran: list, prefer: int | None = None):
    """The preferred candidate if it passes the filters, else the first that passes, else the first that ran."""
    for c in ran:
        if c[0] == prefer and c[1]:
            return c
    return next((c for c in ran if c[1]), next((c for c in ran if c[0] == prefer), ran[0]))


class Builder:
    def __init__(self, backend, n: int, tries: int, temp: float, min_p: float, max_tokens: int,
                 gpu_max_idle: float = 30 * 60, models: dict | None = None, improver=None) -> None:
        """`models` maps a model name other than "default" to a zero-argument function that makes its backend
        (called on first use). `improver(prompt, size, max_edge) -> (prompt, cost)` serves "improve": true."""
        self.backend, self.n, self.tries = backend, n, tries
        self.make, self.made, self.models_lock = models or {}, {}, threading.Lock()
        self.improver = improver
        self.temp, self.min_p, self.max_tokens = temp, min_p, max_tokens
        self.gpu_on, self.gpu_max_idle, self.last_used = False, gpu_max_idle, time.time()
        self.gpu_lock = threading.Lock()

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

    def improve(self, prompt: str, size: str) -> tuple[str, float]:
        if self.improver is None:
            raise RuntimeError("this server has no prompt improver")
        return self.improver(prompt.strip(), size, SIZES[size])

    def build(self, prompt: str, size: str, model: str = "default", improve: bool = False) -> dict:
        backend = self.backend_for(model)
        n, api = getattr(backend, "n", self.n), API.get(model, "dsl")
        size = size if size in SIZES else "medium"
        rec = {"prompt": prompt.strip(), "size": size, "max_edge": SIZES[size]}
        messages = [{"role": "user", "content": user_message(rec)}]
        t0, cost, cold, tried, errors = time.time(), 0.0, False, 0, []
        gen = load = 0.0
        extra = {}
        if improve:
            rec["prompt"], cost = self.improve(prompt, size)
            messages = [{"role": "user", "content": user_message(rec)}]
            extra = {"improved_prompt": rec["prompt"]}
        for _ in range(self.tries):
            r = backend.generate(messages, n, self.temp, self.min_p, self.max_tokens)
            cost += r.get("cost_usd", 0.0)
            cold |= r.get("cold_start", False)
            gen, load = gen + r["gen_seconds"], load + r.get("load_seconds", 0.0)
            ran, errs = evaluate(r["texts"], rec["max_edge"], api)
            tried += len(r["texts"])
            errors += errs
            if ran:
                _, ok, text, prog, res, chk = pick(ran)
                build = add_bed_heads(res["build"])
                return {"ok": True, **build, "notes": notes_of(text), "program": prog, **extra,
                        "info": self._info(backend, model, size, build, ok, chk, tried, t0, cold, load, gen, cost)}
        return {"ok": False, "error": f"no program ran in {tried} tries", "errors": errors[-5:], **extra,
                "info": {"seconds": round(time.time() - t0, 1), "cost_usd": round(cost, 4)}}

    def _info(self, backend, model, size, build, ok, chk, tried, t0, cold, load, gen, cost) -> dict:
        blocks = build["blocks"]
        bbox = [max(b[k] for b in blocks) - min(b[k] for b in blocks) + 1 for k in range(3)] if blocks else []
        return {"size": size, "blocks": len(blocks), "bbox": bbox, "passed_filters": ok,
                "filter_reasons": chk["reasons"], "candidates_tried": tried, "seconds": round(time.time() - t0, 1),
                "cold_start": cold, "model_load_seconds": round(load, 1), "generate_seconds": round(gen, 1),
                "cost_usd": round(cost, 4), "backend": backend.name, "model": model}

    def build_stream(self, prompt: str, size: str, min_interval: float = 0.4, model: str = "default",
                     improve: bool = False):
        """Yield the /build/stream events (see the module docstring)."""
        backend = self.backend_for(model)
        n, api = getattr(backend, "n", self.n), API.get(model, "dsl")
        size = size if size in SIZES else "medium"
        rec = {"prompt": prompt.strip(), "size": size, "max_edge": SIZES[size]}
        messages = [{"role": "user", "content": user_message(rec)}]
        yield {"type": "start", "size": size, "max_edge": rec["max_edge"], "backend": backend.name}
        t0, cost, cold, tried, errors = time.time(), 0.0, False, 0, []
        gen = load = 0.0
        sent: dict = {}  # what the client has now
        if improve:
            rec["prompt"], cost = self.improve(prompt, size)
            messages = [{"role": "user", "content": user_message(rec)}]
            yield {"type": "prompt", "prompt": rec["prompt"]}

        def accept(text: str) -> bool:  # MLX: stop sampling at the first candidate that passes the filters
            ran, _ = evaluate([text], rec["max_edge"], api)
            return bool(ran and ran[0][1])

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
                    res = execute(prefix, api=api)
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
            ran, errs = evaluate(r["texts"], rec["max_edge"], api)
            tried += len(r["texts"])
            errors += errs
            if ran:
                _, ok, text, prog, res, chk = pick(ran, prefer=r["stream_index"])
                build = add_bed_heads(res["build"])
                put, gone = diff(sent, block_map(res["build"]))
                yield {"type": "final", "ok": True, "set": put, "remove": gone, "notes": notes_of(text),
                       "program": prog, "info": self._info(backend, model, size, build, ok, chk, tried, t0, cold, load, gen, cost)}
                return
        yield {"type": "final", "ok": False, "error": f"no program ran in {tried} tries", "errors": errors[-5:],
               "remove": [list(p) for p in sent],
               "info": {"seconds": round(time.time() - t0, 1), "cost_usd": round(cost, 4)}}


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

        def _stream(self, prompt: str, size: str, model: str, improve: bool) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            improved = None
            try:
                for ev in builder.build_stream(prompt, size, model=model, improve=improve):
                    self._chunk(ev)
                    if ev["type"] == "prompt":
                        improved = ev["prompt"]
                    if ev["type"] == "final":
                        log_build(prompt, size, model, ev, improved)
                        print(f"[stream] -> ok={ev['ok']} {json.dumps(ev.get('info'))}", flush=True)
            except (BrokenPipeError, ConnectionResetError):
                print("[stream] client went away", flush=True)
                return
            except Exception as e:
                traceback.print_exc()
                self._chunk({"type": "final", "ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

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
            if path not in ("/build", "/build/stream"):
                return self._send(404, {"ok": False, "error": "not found"})
            try:
                req = json.loads(raw or b"{}")
                prompt = str(req.get("prompt", "")).strip()
                if not prompt:
                    return self._send(400, {"ok": False, "error": "empty prompt"})
                size = str(req.get("size", "medium")).lower()
                model = str(req.get("model") or "default").lower()
                if model not in MODELS:
                    return self._send(400, {"ok": False, "error": f"unknown model {model!r}: use one of {', '.join(MODELS)}"})
                improve = bool(req.get("improve"))
                print(f"[build{'/stream' if path.endswith('stream') else ''}] {size}, {model} model"
                      f"{', improved prompt' if improve else ''}: {prompt}", flush=True)
                if path == "/build/stream":
                    return self._stream(prompt[:1000], size, model, improve)
                out = builder.build(prompt[:1000], size, model, improve)
                log_build(prompt[:1000], size, model, out, out.get("improved_prompt"))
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
    ap.add_argument("--n", type=int, default=3, help="candidates sampled per batch (in parallel)")
    ap.add_argument("--tries", type=int, default=2, help="batches before giving up")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--gpu-max-idle", type=float, default=30,
                    help="minutes without a build before a kept-on GPU (POST /gpu) is turned off")
    ap.add_argument("--teacher-model", default="claude-opus-5-5",
                    help='Claude model for "model": "teacher" and "mcbench" requests and for "improve": true')
    ap.add_argument("--teacher-effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                    help="how much the teacher thinks before writing: higher is slower to the first block")
    args = ap.parse_args()

    if args.backend == "mlx":
        if not args.mlx_model:
            ap.error("--backend mlx needs --mlx-model")
        backend = MLXBackend(args.mlx_model)
    else:
        backend = ModalBackend()
    builder = Builder(backend, args.n, args.tries, args.temp, args.min_p, args.max_tokens, args.gpu_max_idle * 60,
                      models={"teacher": lambda: ClaudeBackend(args.teacher_model, args.teacher_effort),
                              "mcbench": lambda: ClaudeBackend(args.teacher_model, args.teacher_effort,
                                                               system=MCBENCH_SYSTEM)},
                      improver=PromptImprover(args.teacher_model))
    if backend.name == "modal":  # a kept-on GPU from before a restart would have no watchdog: reset it
        builder.set_gpu(False)
        threading.Thread(target=builder.watchdog, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(builder))
    print(f"textcraft build server ({backend.name}) on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
