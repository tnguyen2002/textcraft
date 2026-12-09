"""SFT of the Qwen3.5-4B student with Halo on one Modal B200.

Uploads data/sft/<name>/train.jsonl into the image, full-fine-tunes Qwen/Qwen3.5-4B with Halo, and writes the
checkpoint to the Modal volume `textcraft` under checkpoints/<name>. Download it afterwards with:

    modal volume get textcraft checkpoints/<name> checkpoints/

The checkpoint keeps the multimodal class (no text_only_model) so it has the same layout as the hub release:
mlx_lm.convert and vLLM load it unchanged. The dataset is text-only, which Halo trains as a text run.
Training uses the checkpoint's own chat template. Rows from programs.build_sft carry the teacher's plan in a
<think> block, which the template renders as the turn's thinking: sample the result with thinking on. Rows
without one render an empty <think></think> block, the thinking-off generation prompt.

--model picks another base (mistralai/Ministral-3-8B-Instruct-2512-BF16: no packing, "[/INST]" as the assistant
marker; train it on rows built with programs.build_sft --plan plain --system).

Usage:
    modal run training/modal_sft.py --name sft_v3                      # full run
    modal run training/modal_sft.py --name sft_v3 --max-steps 5        # smoke test
"""

from __future__ import annotations

from pathlib import Path

import modal

HALO = "1.3.0"
GPU = __import__("os").environ.get("TEXTCRAFT_GPU", "B200")  # B200 (Hopper hits an fla Triton bug on Qwen3.5 backward)
ARCH = "blackwell" if GPU.startswith("B") else "hopper"
ROOT = Path(__file__).resolve().parent.parent

app = modal.App("textcraft-sft")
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
    .add_local_dir(ROOT / "data" / "sft", "/data/sft")
)


@app.function(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=6 * 3600)
def train(name: str, data: str, epochs: float, lr: float, max_steps: int, save_steps: int,
          model: str = "Qwen/Qwen3.5-4B") -> int:
    import os

    import whitehalo as wh

    for d in ("hf/datasets", "tmp", "checkpoints", "runs"):
        (Path("/vol") / d).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    # Halo stages its config in the temp dir; a container can start with TMPDIR pointing somewhere read-only
    import tempfile

    os.environ["TMPDIR"], tempfile.tempdir = "/vol/tmp", None
    os.environ["TENSORBOARD_LOGGING_DIR"] = f"/vol/runs/{name}"  # transformers 5 has no logging_dir argument
    out = Path("/vol/checkpoints") / name
    cfg_file = Path(model) / "config.json"  # a checkpoint on the volume: its path need not name the model family
    mistral = "mistral" in model.lower() or (cfg_file.exists() and "mistral" in cfg_file.read_text().lower())  # settings of Halo's examples/sft/ministral3 recipe
    extra = {
        "conversation_field": "prompt",
        "assistant_message_template": "[/INST]" if mistral else "<|im_start|>assistant\n",
        "test_size": 0.03,
        "use_peft": False,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 4,  # 16 packed rows of up to max_length tokens per step
        "gradient_checkpointing": True,
        "num_train_epochs": epochs,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "max_length": 6400,  # the longest sft_v3 example is about 6,100 tokens
        "packing": not mistral,  # off for ministral3 until Halo shows packed rows stay apart (its issue #225)
        **({"use_liger_kernel": False, "gradient_checkpointing_kwargs": {"use_reentrant": False}} if mistral else {}),
        "eval_strategy": "steps",
        "eval_steps": 50,
        "save_strategy": "steps" if save_steps > 0 else "epoch",
        "save_steps": save_steps if save_steps > 0 else 500,
        "save_total_limit": 8,  # keep the intermediate checkpoints (checkpoints/<name>/checkpoint-<step>)
        "save_only_model": True,
        "logging_steps": 5,
        "logging_first_step": True,
        "report_to": "tensorboard",  # event files in /vol/runs/<run>; training/runs.py pulls, views and shares them
        "log_decoded_samples": True,
    }
    if max_steps > 0:
        extra.update(max_steps=max_steps, save_strategy="no", eval_strategy="no")
    cfg = wh.InlineConfig(
        model_name_or_path=model,
        output_dir=out,
        dataset=(f"/data/sft/{data}/train.jsonl",),
        extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in extra.items()),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(name: str = "sft_v3", data: str = "", epochs: float = 2.0, lr: float = 1e-5, max_steps: int = 0,
         save_steps: int = 0, model: str = "Qwen/Qwen3.5-4B") -> None:
    """--data: the folder under data/sft to train on (default: --name). --save-steps: checkpoint every that many
    steps instead of once per epoch."""
    rc = train.remote(name, data or name, epochs, lr, max_steps, save_steps, model)
    if rc != 0:
        raise SystemExit(rc)
