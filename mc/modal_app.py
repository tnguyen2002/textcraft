"""Serve the trained student (DPO round 3) on Modal for the in-game /build command.

A Modal class that loads the checkpoint into vLLM once per container and samples n programs per request.
The container scales to zero after SCALEDOWN seconds idle, so you pay only while builds are being made.
The local build server (mc/server.py) calls it with the Modal client; nothing is exposed on the web.

    uv run modal deploy mc/modal_app.py          # once (and after editing this file)
    uv run modal app stop textcraft-build        # stop it (it also stops itself when idle)

Settings (environment variables at deploy time):
    TEXTCRAFT_BUILD_GPU        GPU type (default H100: fastest and, per token, cheapest for this 4B model)
    TEXTCRAFT_BUILD_MODEL      checkpoint dir on the `textcraft` volume (default checkpoints/dpo_r3)
    TEXTCRAFT_BUILD_SCALEDOWN  idle seconds before the container shuts down (default 120)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import modal

GPU = os.environ.get("TEXTCRAFT_BUILD_GPU", "H100")
MODEL = os.environ.get("TEXTCRAFT_BUILD_MODEL", "checkpoints/dpo_r3")
SCALEDOWN = int(os.environ.get("TEXTCRAFT_BUILD_SCALEDOWN", "120"))

app = modal.App("textcraft-build")
volume = modal.Volume.from_name("textcraft", version=2)
image = (  # same image as training/modal_sample.py
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.32.0")
    # compile caches on the volume make later cold starts faster
    .env({"HF_HOME": "/vol/hf", "CUDA_HOME": "/usr/local/cuda", "VLLM_CACHE_ROOT": "/vol/vllm_cache",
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
class Builder:
    @modal.enter()
    def load(self) -> None:
        from vllm import LLM

        t0 = time.time()
        self.llm = LLM(model=resolve(os.environ["TEXTCRAFT_BUILD_MODEL"]), dtype="bfloat16", max_model_len=8192,
                       gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0, "video": 0})
        self.load_seconds = time.time() - t0
        self.fresh = True

    @modal.method()
    def generate(self, messages: list[dict], n: int = 3, temp: float = 1.0, min_p: float = 0.05,
                 max_tokens: int = 6144, seed: int | None = None) -> dict:
        """Sample n replies to one chat (thinking off, as in training). Returns texts and timings."""
        from vllm import SamplingParams

        t0 = time.time()
        params = SamplingParams(n=n, temperature=temp, min_p=min_p, max_tokens=max_tokens, seed=seed)
        out = self.llm.chat([messages], params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        texts = [c.text for c in out[0].outputs]
        cold, self.fresh = self.fresh, False
        return {"texts": texts, "tokens": [len(c.token_ids) for c in out[0].outputs],
                "gen_seconds": time.time() - t0, "cold_start": cold,
                "load_seconds": self.load_seconds if cold else 0.0, "gpu": GPU}
