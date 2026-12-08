"""Run a pairwise VLM judge on known-winner pairs, in both orders (good build as A, then as B).

Backends:
  mlx         local vision model via mlx-vlm (free; e.g. mlx-community/Qwen3.5-9B-MLX-4bit)
  openrouter  hosted vision model via OpenRouter's OpenAI-compatible API (needs OPENROUTER_API_KEY)

Each build is its tiled 5-view sheet (4 corner views + top-down), resized to --image-width. Results are
appended to <out> (resumable). Score them with judge/report.py.

Usage:
    uv run python -m judge.run --backend mlx --model mlx-community/Qwen3.5-9B-MLX-4bit \\
        --pairs data/judge/pairs_v1/pairs.jsonl --out data/judge/results/qwen3.5-9b.jsonl
    uv run python -m judge.run --backend openrouter --model qwen/qwen3.8-27b --limit 20 --out ...
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path

from PIL import Image

SYSTEM = """You judge Minecraft builds that were made from a player's text request. You will see two builds, A and B. Each build is one image with 5 views of it: four angled corner views and one top-down view.

Each build is automatically framed to fill its views, so how large a build looks on screen tells you nothing about its real size. A bigger or busier build is not better by itself.

Judge in this order of importance:
1. Prompt adherence: does it build what was asked (the right structure, features, materials, colors and counts)?
2. Structural coherence: does it look like a real, intact build? Penalize holes, missing pieces, floating blocks, broken or distorted proportions, and random clashing materials.
3. Detail and craft: depth in walls, sensible material choices, stairs/slabs/fences/windows used for shape and trim.
4. Aesthetics.

Reply with JSON only, no other text:
{"reasoning": "<1-3 short sentences>", "winner": "A" or "B" or "tie", "confidence": <1-5>}
Answer "tie" only if the builds are genuinely equal in quality."""


def user_text(prompt: str, combined: bool = False) -> str:
    where = ("The image shows build A in the top half (labelled A) and build B in the bottom half (labelled B)."
             if combined else "The first image is build A. The second image is build B.")
    return f"Build request: {prompt}\n\n{where} Which build is better?"


# --- images ---------------------------------------------------------------------------------------------

def find_sheet(build_path: str, image_dirs: list[Path]) -> Path:
    stem = Path(build_path).stem
    for d in image_dirs:
        p = d / f"{stem}.png"
        if p.exists():
            return p
    raise FileNotFoundError(f"no rendered sheet for {stem} in {image_dirs}")


def prepared_jpeg(sheet: Path, width: int, cache: Path) -> Path:
    # key on the folder too: different models' renders of the same prompt share a file stem
    out = cache / f"{sheet.parent.name}__{sheet.stem}_{width}.jpg"
    if not out.exists():
        im = Image.open(sheet).convert("RGB")
        h = round(im.height * width / im.width)
        im.resize((width, h), Image.LANCZOS).save(out, "JPEG", quality=88)
    return out


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def combined_jpeg(img_a: Path, img_b: Path, cache: Path) -> Path:
    """One image: A's sheet above B's, each with a large label strip on the left (for judges/providers that
    mishandle two images in one request)."""
    from PIL import ImageDraw, ImageFont

    out = cache / f"{img_a.stem}__{img_b.stem}.jpg"
    if out.exists():
        return out
    a, b = Image.open(img_a).convert("RGB"), Image.open(img_b).convert("RGB")
    label_w, gap = 90, 24
    im = Image.new("RGB", (label_w + a.width, a.height + gap + b.height), "white")
    im.paste(a, (label_w, 0))
    im.paste(b, (label_w, a.height + gap))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 72)
    except OSError:
        font = ImageFont.load_default(size=72)
    d.text((14, a.height // 2 - 40), "A", fill="black", font=font)
    d.text((14, a.height + gap + b.height // 2 - 40), "B", fill="black", font=font)
    d.rectangle([0, a.height + 6, im.width, a.height + gap - 6], fill="#888")
    im.save(out, "JPEG", quality=88)
    return out


# --- parsing --------------------------------------------------------------------------------------------

def parse_verdict(text: str) -> dict:
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.DOTALL))):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        w = str(d.get("winner", "")).strip().upper()
        if w in ("A", "B", "TIE", "NEITHER"):  # "neither": both builds miss the request (a pair to drop)
            return {"winner": w if w in ("A", "B") else w.lower(), "confidence": d.get("confidence"),
                    "reasoning": d.get("reasoning")}
    m = re.search(r'winner"?\s*[:=]\s*"?(A|B|tie|neither)\b', text, re.IGNORECASE)
    if m:
        w = m.group(1).upper()
        return {"winner": w if w in ("A", "B") else w.lower(), "confidence": None, "reasoning": None}
    return {"winner": None, "confidence": None, "reasoning": None}


# --- backends -------------------------------------------------------------------------------------------

class MLXJudge:
    concurrent = False

    def __init__(self, model: str, max_tokens: int) -> None:
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        self.model, self.processor = load(model)
        self.config = load_config(model)
        self.max_tokens = max_tokens

    def judge(self, prompt: str, img_a: Path, img_b: Path | None) -> dict:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        images = [str(img_a)] if img_b is None else [str(img_a), str(img_b)]
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_text(prompt, combined=img_b is None)}]
        try:
            text_prompt = apply_chat_template(self.processor, self.config, messages, num_images=len(images),
                                              enable_thinking=False)
        except TypeError:
            text_prompt = apply_chat_template(self.processor, self.config, messages, num_images=len(images))
        res = generate(self.model, self.processor, text_prompt, image=images,
                       max_tokens=self.max_tokens, temperature=0.0, verbose=False)
        text = res.text if hasattr(res, "text") else str(res)
        return {"raw": text, "cost": 0.0, "usage": {"input": getattr(res, "prompt_tokens", None),
                                                    "output": getattr(res, "generation_tokens", None)}}


class OpenRouterJudge:
    concurrent = True

    def __init__(self, model: str, max_tokens: int, effort: str, system: str | None = None) -> None:
        import openai

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            sys.exit("OPENROUTER_API_KEY is not set")
        self.client = openai.AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=5,
                                         timeout=600)
        self.model, self.max_tokens, self.effort = model, max_tokens, effort
        self.system = system or SYSTEM  # default SYSTEM; training/dpo_round.py passes judge/prompts/dpo_judge.txt

    async def judge(self, prompt: str, img_a: Path, img_b: Path | None) -> dict:
        images = [img_a] if img_b is None else [img_a, img_b]
        content = [{"type": "text", "text": user_text(prompt, combined=img_b is None)}] + [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64(p)}"}} for p in images]
        resp = await self.client.chat.completions.create(
            model=self.model, max_tokens=self.max_tokens, temperature=0.0,
            messages=[{"role": "system", "content": self.system}, {"role": "user", "content": content}],
            extra_body={"reasoning": {"effort": self.effort}, "usage": {"include": True}},
        )
        if not resp.choices:
            raise RuntimeError(f"empty response: {getattr(resp, 'error', None)}")
        u = resp.usage
        return {"raw": resp.choices[0].message.content or "", "cost": float(getattr(u, "cost", 0.0) or 0.0),
                "usage": {"input": u.prompt_tokens, "output": u.completion_tokens},
                "provider": getattr(resp, "provider", None)}


# --- runner ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True, choices=["mlx", "openrouter"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", type=Path, default=Path("data/judge/pairs_v1/pairs.jsonl"))
    ap.add_argument("--image-dirs", type=Path, nargs="+",
                    default=[Path("render/out/teacher_deepseek"), Path("render/out/pairs_v1")])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="only the first N pairs (stratified order)")
    ap.add_argument("--image-width", type=int, default=1536,
                    help="sheet width in px (1536 = full res; at 1024 judges miss small-scale damage like flattening)")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--effort", default="low", help="OpenRouter reasoning effort")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--layout", default="separate", choices=["separate", "combined"],
                    help="separate: two images; combined: one image with A above B")
    args = ap.parse_args()

    pairs = [json.loads(l) for l in args.pairs.open()]
    if args.limit:  # interleave types so a small pilot covers every pair type and level
        buckets: dict = {}
        for p in pairs:
            buckets.setdefault((p["type"], p.get("degradation"), p.get("level")), []).append(p)
        inter = []
        while any(buckets.values()):
            for k in sorted(buckets, key=str):
                if buckets[k]:
                    inter.append(buckets[k].pop(0))
        pairs = inter[: args.limit]
    cache = Path("render/out/judge_cache")
    cache.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        for l in args.out.open():
            r = json.loads(l)
            done.add((r["pair_id"], r["order"]))
    jobs = []
    for p in pairs:
        good = prepared_jpeg(find_sheet(p["good"], args.image_dirs), args.image_width, cache)
        bad = prepared_jpeg(find_sheet(p["bad"], args.image_dirs), args.image_width, cache)
        for order, (a, b), good_label in (("good_first", (good, bad), "A"), ("bad_first", (bad, good), "B")):
            if (p["pair_id"], order) not in done:
                if args.layout == "combined":
                    a, b = combined_jpeg(a, b, cache), None
                jobs.append((p, order, a, b, good_label))
    print(f"{args.backend}:{args.model}  {len(pairs)} pairs, {len(jobs)} judgments to run")
    if not jobs:
        return

    judge = (MLXJudge(args.model, args.max_tokens) if args.backend == "mlx"
             else OpenRouterJudge(args.model, args.max_tokens, args.effort))
    stats = {"n": 0, "correct": 0, "cost": 0.0, "unparsed": 0}
    t0 = time.time()

    def record(p, order, good_label, res):
        v = parse_verdict(res["raw"])
        row = {"pair_id": p["pair_id"], "order": order, "judge": args.model, "good_label": good_label,
               "winner": v["winner"], "correct": v["winner"] == good_label, "confidence": v["confidence"],
               "reasoning": v["reasoning"], "raw": res["raw"][-2000:], "cost": round(res["cost"], 6),
               "usage": res["usage"], "provider": res.get("provider")}
        with args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        stats["n"] += 1
        stats["correct"] += int(row["correct"])
        stats["cost"] += res["cost"]
        stats["unparsed"] += int(v["winner"] is None)
        if stats["n"] % 20 == 0 or stats["n"] == len(jobs):
            rate = (time.time() - t0) / stats["n"]
            print(f"  {stats['n']}/{len(jobs)}  single-judgment accuracy {stats['correct'] / stats['n']:.0%}  "
                  f"unparsed {stats['unparsed']}  ${stats['cost']:.3f}  {rate:.1f}s/judgment", flush=True)

    if not judge.concurrent:
        for p, order, a, b, gl in jobs:
            record(p, order, gl, judge.judge(p["prompt"], a, b))
    else:
        async def go():
            sem = asyncio.Semaphore(args.concurrency)

            async def one(job):
                p, order, a, b, gl = job
                async with sem:
                    try:
                        res = await judge.judge(p["prompt"], a, b)
                    except Exception as e:  # noqa: BLE001 - log and continue; resumable
                        print(f"  {p['pair_id']} {order}: {type(e).__name__}: {e}", file=sys.stderr)
                        return
                record(p, order, gl, res)
            await asyncio.gather(*(one(j) for j in jobs))
        asyncio.run(go())
    n = max(stats["n"], 1)
    print(f"done: {stats['n']} judgments, ${stats['cost']:.3f} (${stats['cost'] / n * 1000:.2f} per 1k judgments)")


if __name__ == "__main__":
    main()
