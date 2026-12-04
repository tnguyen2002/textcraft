"""Local build server for the Minecraft /build command.

POST /build {"prompt": "a small stone watchtower", "size": "small|medium|large"}
  -> {"ok": true, "palette": ["stone_bricks", "oak_stairs[facing=east,half=bottom]", ...],
      "blocks": [[x, y, z, palette_index], ...], "notes": ..., "program": ..., "info": {...}}
     Coordinates follow dsl/spec.md: +x east, +z south, +y up, y = 0 is the first layer above the ground.
GET /health -> {"ok": true, "backend": ...}

Each request formats the prompt exactly like training (programs.generate.user_message, thinking off, no
system prompt), samples n candidate programs in one batch, executes them in the DSL sandbox, and returns
the first that passes the quality filters (filters.check_build), else the first that ran. If none ran it
samples another batch, up to --tries batches.

Backends:
    modal  the deployed Modal app (mc/modal_app.py, `uv run modal deploy mc/modal_app.py`), default
    mlx    a local MLX copy of the checkpoint on Apple Silicon (--mlx-model path; see README)

    uv run python -m mc.server                      # Modal backend on http://127.0.0.1:8765
    uv run python -m mc.server --backend mlx --mlx-model ~/textcraft-models/dpo_r3-mlx
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dsl import execute_many
from filters import check_build
from programs.generate import extract_program, user_message

SIZES = {"small": 16, "medium": 32, "large": 64}
# Modal on-demand GPU prices in $/s (modal.com/pricing, Dec 2026); only for the cost estimate in replies
GPU_PRICE = {"H100": 0.001192, "H200": 0.001386, "A100-80GB": 0.000747, "L40S": 0.000553, "A10": 0.000275,
             "L4": 0.000206, "B200": 0.002081}


class ModalBackend:
    name = "modal"

    def __init__(self) -> None:
        import modal

        self.builder = modal.Cls.from_name("textcraft-build", "Builder")()

    def generate(self, messages: list[dict], n: int, temp: float, min_p: float, max_tokens: int) -> dict:
        r = self.builder.generate.remote(messages, n=n, temp=temp, min_p=min_p, max_tokens=max_tokens)
        secs = r["gen_seconds"] + r["load_seconds"]
        r["cost_usd"] = round(secs * GPU_PRICE.get(r["gpu"], GPU_PRICE["H100"]), 4)
        return r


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


class Builder:
    def __init__(self, backend, n: int, tries: int, temp: float, min_p: float, max_tokens: int) -> None:
        self.backend, self.n, self.tries = backend, n, tries
        self.temp, self.min_p, self.max_tokens = temp, min_p, max_tokens

    def build(self, prompt: str, size: str) -> dict:
        size = size if size in SIZES else "medium"
        rec = {"prompt": prompt.strip(), "size": size, "max_edge": SIZES[size]}
        messages = [{"role": "user", "content": user_message(rec)}]
        t0, cost, cold, tried, errors = time.time(), 0.0, False, 0, []
        gen = load = 0.0
        for _ in range(self.tries):
            r = self.backend.generate(messages, self.n, self.temp, self.min_p, self.max_tokens)
            cost += r.get("cost_usd", 0.0)
            cold |= r.get("cold_start", False)
            gen, load = gen + r["gen_seconds"], load + r.get("load_seconds", 0.0)
            programs = [extract_program(t) for t in r["texts"]]
            results = execute_many([p or "" for p in programs])
            ran = []
            for text, prog, res in zip(r["texts"], programs, results):
                tried += 1
                if prog is None or not res["ok"]:
                    err = res["error"] if prog else {"type": "NoCode", "message": "no code block"}
                    errors.append(f"{err['type']}: {err['message']}"[:200])
                    continue
                chk = check_build(res["build"], rec["max_edge"], res["stats"].get("clipped", 0))
                ran.append((chk["pass"], text, prog, res, chk))
            if ran:
                ok, text, prog, res, chk = next((c for c in ran if c[0]), ran[0])
                build = add_bed_heads(res["build"])
                blocks = build["blocks"]
                bbox = [max(b[k] for b in blocks) - min(b[k] for b in blocks) + 1 for k in range(3)] if blocks else []
                return {"ok": True, **build, "notes": notes_of(text), "program": prog,
                        "info": {"size": size, "blocks": len(blocks), "bbox": bbox, "passed_filters": ok,
                                 "filter_reasons": chk["reasons"], "candidates_tried": tried,
                                 "seconds": round(time.time() - t0, 1), "cold_start": cold,
                                 "model_load_seconds": round(load, 1), "generate_seconds": round(gen, 1),
                                 "cost_usd": round(cost, 4), "backend": self.backend.name}}
        return {"ok": False, "error": f"no program ran in {tried} tries", "errors": errors[-5:],
                "info": {"seconds": round(time.time() - t0, 1), "cost_usd": round(cost, 4)}}


def make_handler(builder: Builder):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send(200, {"ok": True, "backend": builder.backend.name})
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/build":
                return self._send(404, {"ok": False, "error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                prompt = str(req.get("prompt", "")).strip()
                if not prompt:
                    return self._send(400, {"ok": False, "error": "empty prompt"})
                size = str(req.get("size", "medium")).lower()
                print(f"[build] {size}: {prompt}", flush=True)
                out = builder.build(prompt[:1000], size)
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
    args = ap.parse_args()

    if args.backend == "mlx":
        if not args.mlx_model:
            ap.error("--backend mlx needs --mlx-model")
        backend = MLXBackend(args.mlx_model)
    else:
        backend = ModalBackend()
    builder = Builder(backend, args.n, args.tries, args.temp, args.min_p, args.max_tokens)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(builder))
    print(f"textcraft build server ({backend.name}) on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
