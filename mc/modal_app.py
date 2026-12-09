"""Serve the students on Modal for the in-game /build command: the base Qwen3.5-4B and the distilled ones.

Builder(model="checkpoints/xl_r2_pos") is the Ministral 3 8B student (xlarge SFT, then two GRPO rounds), the build server's default: its
plan is plain text before the code, so thinking stays off, and the caller sends its one-line system message.

Builder() is the base model, which writes programs for the two-function API (dsl/spec.md) from the system prompt
alone, with thinking off. Builder(model="checkpoints/sft_v3_r2", think=True) is the student distilled from the
teacher (training/modal_sft.py): it was trained on plan-then-program replies, so it is sampled with thinking on,
and the caller sends it no system prompt. Each (model, think) pair gets its own container. The earlier SFT and
DPO checkpoints on the volume were trained on the earlier DSL and no longer match it.

A Modal class that loads the model into vLLM once per container and samples n programs per request.
The container scales to zero after SCALEDOWN seconds idle, so you pay only while builds are being made.
The local build server (mc/server.py) calls it with the Modal client; nothing is exposed on the web.

    uv run modal deploy mc/modal_app.py          # once (and after editing this file)
    uv run modal app stop textcraft-build        # stop it (it also stops itself when idle)

Settings (environment variables at deploy time):
    TEXTCRAFT_BUILD_GPU        GPU type (default H100: fastest and, per token, cheapest for this 4B model)
    TEXTCRAFT_BUILD_MODEL      a Hugging Face model id, or a checkpoint dir on the `textcraft` volume
                               (default Qwen/Qwen3.5-4B, the base model)
    TEXTCRAFT_BUILD_SCALEDOWN  idle seconds before the container shuts down (default 120)
"""

# no `from __future__ import annotations` here: modal.parameter() needs the real types of model and think
import inspect
import os
import time
import uuid
from pathlib import Path

import modal

GPU = os.environ.get("TEXTCRAFT_BUILD_GPU", "H100")
MODEL = os.environ.get("TEXTCRAFT_BUILD_MODEL", "Qwen/Qwen3.5-4B")
SCALEDOWN = int(os.environ.get("TEXTCRAFT_BUILD_SCALEDOWN", "120"))

app = modal.App("textcraft-build")
volume = modal.Volume.from_name("textcraft", version=2)
image = (  # same image as training/modal_sample.py
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.32.0")
    # compile/JIT caches on the volume, so a cold start reuses them instead of rebuilding (FlashInfer's
    # sampling kernel alone took ~100 s of every start when it lived in the container)
    .env({"HF_HOME": "/vol/hf", "CUDA_HOME": "/usr/local/cuda", "VLLM_CACHE_ROOT": "/vol/vllm_cache",
          "FLASHINFER_WORKSPACE_BASE": "/vol/flashinfer_cache", "TRITON_CACHE_DIR": "/vol/triton_cache",
          "TEXTCRAFT_BUILD_MODEL": MODEL})
)


def resolve(model: str) -> str:
    """A run's output_dir on the volume -> its newest checkpoint-<step>/ (as in training/modal_sample.py)."""
    p = Path(f"/vol/{model}")
    if not p.exists():
        return model  # a hub id
    ckpts = sorted(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1]))
    return str(p if (p / "config.json").exists() or not ckpts else ckpts[-1])


@app.cls(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=15 * 60, scaledown_window=SCALEDOWN,
         max_containers=1)
@modal.concurrent(max_inputs=64)  # vLLM batches requests that arrive together (the server's /build/batch)
class Builder:
    model: str = modal.parameter(default="")  # a hub id or a checkpoint dir on the volume; "" = TEXTCRAFT_BUILD_MODEL
    think: bool = modal.parameter(default=False)  # sample with thinking on (for the distilled student)

    @modal.enter()
    def load(self) -> None:
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        t0 = time.time()
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=resolve(self.model or os.environ["TEXTCRAFT_BUILD_MODEL"]), dtype="bfloat16", max_model_len=24576,  # the system prompt (the API reference, ~4,200 tokens) + a 12,288-token reply
            gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0, "video": 0}))
        self.load_seconds = time.time() - t0
        self.fresh = True
        self.tokenizer = None

    async def _prompt(self, messages: list[dict]) -> str:
        if self.tokenizer is None:
            tok = self.engine.get_tokenizer()
            self.tokenizer = await tok if inspect.isawaitable(tok) else tok
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=self.think)  # as the model was trained

    async def _stream(self, messages, n, temp, min_p, max_tokens, seed, every):
        from vllm import SamplingParams

        t0 = time.time()
        params = SamplingParams(n=n, temperature=temp, min_p=min_p, max_tokens=max_tokens, seed=seed)
        cold, self.fresh = self.fresh, False
        texts, tokens = [""] * n, [0] * n  # with n > 1, each streamed output carries only some candidates
        last = 0.0
        async for out in self.engine.generate(await self._prompt(messages), params, uuid.uuid4().hex,
                                              tokenization_kwargs={"add_special_tokens": False}):
            for c in out.outputs:
                texts[c.index], tokens[c.index] = c.text, len(c.token_ids)
            if time.time() - last >= every:
                last = time.time()
                yield {"texts": list(texts), "tokens": list(tokens), "done": False}
        yield {"texts": texts, "tokens": tokens, "done": True, "gen_seconds": time.time() - t0, "cold_start": cold,
               "load_seconds": self.load_seconds if cold else 0.0, "gpu": GPU}

    @modal.method()
    async def generate_stream(self, messages: list[dict], n: int = 3, temp: float = 1.0, min_p: float = 0.05,
                              max_tokens: int = 12288, seed: int | None = None, every: float = 0.3):
        """Sample n replies to one chat, yielding the texts so far about every `every` seconds.

        Each update: {"texts": [...], "tokens": [...], "done": bool}; the last (done) one adds timings."""
        async for update in self._stream(messages, n, temp, min_p, max_tokens, seed, every):
            yield update

    @modal.method()
    async def warm(self) -> dict:
        """Start a container (loading the model) ahead of the first /build; returns once it is ready."""
        return {"load_seconds": self.load_seconds, "gpu": GPU}

    @modal.method()
    async def generate(self, messages: list[dict], n: int = 3, temp: float = 1.0, min_p: float = 0.05,
                       max_tokens: int = 12288, seed: int | None = None) -> dict:
        """Sample n replies to one chat and return them when all are done."""
        final = None
        async for final in self._stream(messages, n, temp, min_p, max_tokens, seed, every=1e9):
            pass
        return final
