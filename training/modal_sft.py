"""SFT of the Qwen3.5-4B student with Halo on one Modal B200.

Uploads data/sft/<name>/train.jsonl into the image, full-fine-tunes Qwen/Qwen3.5-4B with Halo, and writes the
checkpoint to the Modal volume `textcraft` under checkpoints/<name>. Download it afterwards with:

    modal volume get textcraft checkpoints/<name> checkpoints/

The checkpoint keeps the multimodal class (no text_only_model) so it has the same layout as the hub release:
mlx_lm.convert and vLLM load it unchanged. The dataset is text-only, which Halo trains as a text run.
Training uses the checkpoint's own chat template; with no reasoning in the data each assistant turn renders
an empty <think></think> block, byte-identical to the thinking-off generation prompt programs.student uses.

Usage:
    modal run training/modal_sft.py --name sft_v1                      # full run
    modal run training/modal_sft.py --name sft_v1 --max-steps 5        # smoke test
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
        "HALO_DATA_ROOT": "/vol",
        "HALO_IN_CONTAINER": "1",
    })
    .add_local_dir(ROOT / "data" / "sft", "/data/sft")
)


@app.function(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=6 * 3600)
def train(name: str, epochs: float, lr: float, max_steps: int) -> int:
    import os

    import whitehalo as wh

    for d in ("hf/datasets", "tmp", "checkpoints"):
        (Path("/vol") / d).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    out = Path("/vol/checkpoints") / name
    extra = {
        "conversation_field": "prompt",
        "assistant_message_template": "<|im_start|>assistant\n",
        "test_size": 0.03,
        "use_peft": False,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 4,  # 16 packed rows x 4096 tokens = ~65k tokens per step
        "gradient_checkpointing": True,
        "num_train_epochs": epochs,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "max_length": 4096,
        "packing": True,
        "eval_strategy": "steps",
        "eval_steps": 50,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "save_only_model": True,
        "logging_steps": 5,
        "logging_first_step": True,
        "report_to": "none",
        "log_decoded_samples": True,
    }
    if max_steps > 0:
        extra.update(max_steps=max_steps, save_strategy="no", eval_strategy="no")
    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3.5-4B",
        output_dir=out,
        dataset=(f"/data/sft/{name}/train.jsonl",),
        extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in extra.items()),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(name: str = "sft_v1", epochs: float = 2.0, lr: float = 1e-5, max_steps: int = 0) -> None:
    rc = train.remote(name, epochs, lr, max_steps)
    if rc != 0:
        raise SystemExit(rc)
