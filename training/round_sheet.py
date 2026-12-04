"""Side-by-side sheet: the same validation prompts, one column per model (SFT, then each DPO round).

Uses one isometric view (<id>_ne.png) per build. A cell is blank with the failure reason when that model's
program failed or was filtered.

Usage:
    uv run python -m training.round_sheet --n 10 --out render/out/rounds_sheet.jpg
"""

from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

MODELS = [  # (label, eval run, render dir)
    ("SFT", "data/eval/sft_v1_200.jsonl", "render/out/eval_sft_v1_200"),
    ("DPO r1", "data/eval/dpo_r1.jsonl", "render/out/eval_dpo_r1"),
    ("DPO r2 (retry)", "data/eval/dpo_r2b.jsonl", "render/out/eval_dpo_r2b"),
    ("DPO r3 (best)", "data/eval/dpo_r3_6k.jsonl", "render/out/eval_dpo_r3_6k"),
    ("DPO r4", "data/eval/dpo_r4.jsonl", "render/out/eval_dpo_r4"),
    ("DPO r4b", "data/eval/dpo_r4b.jsonl", "render/out/eval_dpo_r4b"),
]


def font(size: int) -> ImageFont.FreeTypeFont:
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ids", nargs="*", help="specific prompt ids instead of a random pick")
    ap.add_argument("--view", default="ne")
    ap.add_argument("--cell", type=int, default=360)
    ap.add_argument("--out", type=Path, default=Path("render/out/rounds_sheet.jpg"))
    args = ap.parse_args()

    models = []
    for label, run, rdir in MODELS:
        f = Path(run).with_name(Path(run).stem + "_filtered.jsonl")
        if f.exists():
            models.append((label, {r["id"]: r for r in map(json.loads, f.open())}, Path(rdir)))
    common = sorted(set.intersection(*(set(m[1]) for m in models)))
    if args.ids:
        ids = args.ids
    else:  # prompts where at least 3 models produced a build, so the rows are worth looking at
        good = [i for i in common
                if sum(m[1][i]["passed"] and (m[2] / f"{i}_{args.view}.png").exists() for m in models) >= 3]
        ids = random.Random(args.seed).sample(good, min(args.n, len(good)))

    c, label_w, head_h = args.cell, 300, 44
    W, H = label_w + c * len(models), head_h + c * len(ids)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    fh, fp, fs = font(22), font(15), font(14)
    for j, (label, _, _) in enumerate(models):
        d.text((label_w + j * c + c // 2, head_h // 2), label, fill="black", font=fh, anchor="mm")
    for i, pid in enumerate(ids):
        y = head_h + i * c
        d.line([(0, y), (W, y)], fill="#ddd")
        rec = models[0][1][pid]
        txt = textwrap.fill(rec["prompt"], 34)
        d.multiline_text((10, y + 10), txt, fill="#222", font=fp, spacing=3)
        d.text((10, y + c - 22), f"{rec['category']} · {rec['size']}", fill="#888", font=fs)
        for j, (_, recs, rdir) in enumerate(models):
            x, r = label_w + j * c, recs[pid]
            png = rdir / f"{pid}_{args.view}.png"
            if r["passed"] and png.exists():
                im = Image.open(png).convert("RGB")
                im.thumbnail((c - 8, c - 8))
                sheet.paste(im, (x + (c - im.width) // 2, y + (c - im.height) // 2))
            else:
                why = "filtered" if r.get("executed") else "program failed"
                d.text((x + c // 2, y + c // 2), why, fill="#c33", font=fp, anchor="mm")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=88)
    print(f"{len(ids)} prompts x {len(models)} models -> {args.out}")


if __name__ == "__main__":
    main()
