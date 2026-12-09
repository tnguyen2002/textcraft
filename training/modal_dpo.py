"""The DPO step with Halo on one Modal B200.

Trains the checkpoint --base (a directory on the `textcraft` volume) on data/dpo/<round>/dpo.jsonl and writes
checkpoints/<out>. The reference model is --base itself (a frozen copy). Loss is sigmoid DPO plus a small SFT term
on the chosen replies, which keeps both log-probs from sliding down together.

--base can be an SFT checkpoint or an earlier DPO output: online DPO (training/online_dpo.py) trains each round
from the previous round's checkpoint, which is then also that round's reference.

Qwen3.5 checkpoints train with data/dpo/qwen3.5-nothink.jinja; Ministral ones with their own chat template (the
rows carry the student's system message, so the template adds no default one) and the settings of Halo's
ministral3 recipe, as in training/modal_sft.py.

Usage:
    modal run training/modal_dpo.py --round r1 --out dpo_r1
    modal run training/modal_dpo.py --round r1 --out dpo_r1 --max-steps 3   # smoke (saves nothing)
    modal run training/modal_dpo.py --round online1/online1_r02 --base checkpoints/online1_r01 --out online1_r02
"""

from __future__ import annotations

from pathlib import Path

import modal

HALO = "1.3.0"
GPU = __import__("os").environ.get("TEXTCRAFT_GPU", "B200")  # B200 (Hopper hits an fla Triton bug on Qwen3.5 backward)
ARCH = "blackwell" if GPU.startswith("B") else "hopper"
ROOT = Path(__file__).resolve().parent.parent

app = modal.App("textcraft-dpo")
volume = modal.Volume.from_name("textcraft", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{ARCH}-{HALO}")
    .entrypoint([])
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO}'")
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/vol/hf",
        "HF_DATASETS_CACHE": "/vol/hf/datasets",
        "TMPDIR": "/vol/tmp",
        # Halo's scratch: unset, it takes the largest mount it finds, which on Modal can be the read-only
        # /__modal/.debug_shell, and staging its config there fails
        "HALO_SCRATCH": "/vol",
        "HALO_DATA_ROOT": "/vol",
        "HALO_IN_CONTAINER": "1",
    })
    .add_local_dir(ROOT / "data" / "dpo", "/data/dpo", ignore=["**/builds/**"])
)


def resolve(path: str) -> str:
    """A run's output_dir holds checkpoint-<step>/ subdirs; use the newest one."""
    p = Path(path)
    if (p / "config.json").exists():
        return str(p)
    ckpts = sorted(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint in {p}")
    return str(ckpts[-1])


@app.function(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=6 * 3600)
def train(round_: str, base: str, out: str, beta: float, lr: float, sft_weight: float, max_steps: int) -> int:
    import os

    import whitehalo as wh

    for d in ("hf/datasets", "tmp", "checkpoints", "runs"):
        (Path("/vol") / d).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    # Halo stages its config in the temp dir; a container can start with TMPDIR pointing somewhere read-only
    import json
    import tempfile

    os.environ["TMPDIR"], tempfile.tempdir = "/vol/tmp", None
    model = resolve(f"/vol/{base}")
    mistral = "mistral" in json.loads((Path(model) / "config.json").read_text()).get("model_type", "")
    os.environ["TENSORBOARD_LOGGING_DIR"] = f"/vol/runs/{out}"  # transformers 5 has no logging_dir argument
    extra = {
        "test_size": 0.03,
        "beta": beta,
        "loss_type": ["sigmoid", "sft"],
        "loss_weights": [1.0, sft_weight],
        "use_peft": False,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 16,  # 32 pairs per step
        "gradient_checkpointing": True,
        "num_train_epochs": 1.0,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "max_length": 5120,  # the student's longest replies are about 3,000 tokens
        "eval_strategy": "steps",
        "eval_steps": 25,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "save_only_model": True,
        "logging_steps": 2,
        "logging_first_step": True,
        "report_to": "tensorboard",  # event files in /vol/runs/<run>; training/runs.py pulls, views and shares them
    }
    if mistral:  # Halo's ministral3 recipe; the checkpoint's own chat template
        extra.update(use_liger_kernel=False, gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        # Qwen3.5's own template with enable_thinking forced off: the prompt then ends in the empty
        # <think></think> block exactly as at sampling time (the default render ends in "<think>\n")
        extra.update(chat_template="/data/dpo/qwen3.5-nothink.jinja", force_chat_template=True)
    if max_steps > 0:
        extra.update(max_steps=max_steps, eval_strategy="no", save_strategy="no")
    cfg = wh.InlineConfig(
        model_name_or_path=model,
        output_dir=Path("/vol/checkpoints") / out,
        dataset=(f"/data/dpo/{round_}/dpo.jsonl",),
        extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in extra.items()),
    )
    result = wh.dpo(cfg)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(round: str, out: str, base: str = "checkpoints/sft_v1", beta: float = 0.1, lr: float = 1e-6,
         sft_weight: float = 0.5, max_steps: int = 0) -> None:
    rc = train.remote(round, base, out, beta, lr, sft_weight, max_steps)
    if rc != 0:
        raise SystemExit(rc)
