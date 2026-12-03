"""Sample candidate programs from a student checkpoint with vLLM on one Modal GPU.

Reads a prompts JSONL (programs.generate format), renders each prompt with the checkpoint's chat template and
thinking off (no system prompt, the same user turn as training), samples --n completions per prompt, and
writes one row per prompt with all completions to --out locally.

The checkpoint is a directory on the Modal volume `textcraft` (e.g. checkpoints/sft_v1), or a hub id.

Usage:
    modal run training/modal_sample.py --model checkpoints/sft_v1 --prompts data/dpo/r1_prompts.jsonl \\
        --out data/dpo/r1_samples.jsonl --n 2 --temp 1.0 --min-p 0.05
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("textcraft-sample")
volume = modal.Volume.from_name("textcraft", create_if_missing=True, version=2)
image = (
    # CUDA devel base: vLLM/flashinfer JIT-compile some kernels at startup and need nvcc (torch is cu130)
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.32.0")  # the version Halo pins for rollouts
    .env({"HF_HOME": "/vol/hf", "CUDA_HOME": "/usr/local/cuda"})
)


@app.function(image=image, gpu=__import__("os").environ.get("TEXTCRAFT_SAMPLE_GPU", "H100"), volumes={"/vol": volume}, timeout=4 * 3600)
def sample(model: str, messages: list[list[dict]], n: int, temp: float, min_p: float, max_tokens: int,
           seed: int) -> list[list[str]]:
    from vllm import LLM, SamplingParams

    path = model
    if Path(f"/vol/{model}").exists():  # a run's output_dir: use its newest checkpoint-<step>/
        p = Path(f"/vol/{model}")
        ckpts = sorted(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1]))
        path = str(p if (p / "config.json").exists() or not ckpts else ckpts[-1])
    llm = LLM(model=path, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=0.9, seed=seed,
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(n=n, temperature=temp, min_p=min_p, max_tokens=max_tokens, seed=seed)
    outs = llm.chat(messages, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)
    return [[c.text for c in o.outputs] for o in outs]


@app.local_entrypoint()
def main(model: str, prompts: str, out: str, n: int = 2, temp: float = 1.0, min_p: float = 0.05,
         max_tokens: int = 4096, seed: int = 0) -> None:
    from programs.generate import user_message

    rows = [json.loads(l) for l in open(prompts)]
    messages = [[{"role": "user", "content": user_message(r)}] for r in rows]
    texts = sample.remote(model, messages, n, temp, min_p, max_tokens, seed)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r, t in zip(rows, texts):
            f.write(json.dumps({**r, "model": model, "temp": temp, "min_p": min_p, "samples": t}) + "\n")
    print(f"wrote {len(rows)} prompts x {n} samples to {out}")
