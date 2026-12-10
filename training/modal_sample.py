"""Sample candidate programs from a student checkpoint with vLLM on one Modal GPU.

Reads a prompts JSONL (programs.generate format), renders each prompt with the checkpoint's chat template and
thinking off (no system prompt, the same user turn as training), samples --n completions per prompt, and
writes one row per prompt with all completions to --out locally. --think samples with thinking on, for a
student trained on plan-then-program rows (programs.build_sft): each sample is then "<plan>\n</think>\n\n```python...".
--system puts the build system prompt (the function reference) first, for the base model, which only knows the
building functions from it. --student-system puts STUDENT_SYSTEM first instead, the short system prompt the
Ministral student (checkpoints/sft_v3_ministral8b) was trained with; without one, Ministral's chat template
would insert its own long default. Each row also gets "system" (the system prompt sent, or null) and "finish": why each sample stopped ("stop", or "length" when it hit --max-tokens).

The checkpoint is a directory on the Modal volume `textcraft` (e.g. checkpoints/sft_v1), or a hub id.

Usage:
    modal run training/modal_sample.py --model checkpoints/sft_v1 --prompts data/eval/prompts200.jsonl \\
        --out data/eval/sft_v1_samples.jsonl --n 2 --temp 1.0 --min-p 0.05
    modal run training/modal_sample.py --model checkpoints/sft_v3_ministral8b --student-system \
        --prompts data/eval/xlarge_val/prompts.jsonl --out data/eval/xlarge_val/samples.jsonl --n 4 --max-tokens 8192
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
           seed: int, think: bool = False) -> list[list[tuple[str, str]]]:
    from vllm import LLM, SamplingParams

    path = model
    if Path(f"/vol/{model}").exists():  # a run's output_dir: use its newest checkpoint-<step>/
        p = Path(f"/vol/{model}")
        ckpts = sorted(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1]))
        path = str(p if (p / "config.json").exists() or not ckpts else ckpts[-1])
    llm = LLM(model=path, dtype="bfloat16", max_model_len=24576, gpu_memory_utilization=0.9, seed=seed,
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(n=n, temperature=temp, min_p=min_p, max_tokens=max_tokens, seed=seed)
    outs = llm.chat(messages, params, chat_template_kwargs={"enable_thinking": think}, use_tqdm=True)
    return [[(c.text, c.finish_reason or "") for c in o.outputs] for o in outs]


@app.local_entrypoint()
def main(model: str, prompts: str, out: str, n: int = 2, temp: float = 1.0, min_p: float = 0.05,
         max_tokens: int = 12288, seed: int = 0, think: bool = False, system: bool = False,
         student_system: bool = False) -> None:
    from mc.server import request_text, with_system
    from programs.build_sft import STUDENT_SYSTEM

    rows = [json.loads(l) for l in open(prompts)]
    messages = [[{"role": "user", "content": request_text(r)}] for r in rows]
    sent = None
    if system:
        messages = [with_system(m) for m in messages]
        sent = messages[0][0]["content"] if messages else None
    elif student_system:
        messages = [[{"role": "system", "content": STUDENT_SYSTEM}, *m] for m in messages]
        sent = STUDENT_SYSTEM
    got = sample.remote(model, messages, n, temp, min_p, max_tokens, seed, think)
    texts, finish = [[t for t, _ in g] for g in got], [[f for _, f in g] for g in got]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r, t, fin in zip(rows, texts, finish):
            f.write(json.dumps({**r, "model": model, "temp": temp, "min_p": min_p, "think": think, "system": sent,
                                "samples": t, "finish": fin}) + "\n")
    print(f"wrote {len(rows)} prompts x {n} samples to {out}")
