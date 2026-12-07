"""Grade one build on several axes, with a judge that can look around it (the reward for GRPO).

The judge (a vision model on OpenRouter) gets the build request, exact facts about the build, the program that
made it with its comments removed, and five pictures of the whole build. It may then ask for more pictures or
block counts through tools (a view from any side, a cutaway, a view from inside, the blocks in a box), up to
--looks times, and finally submits a 0-10 score with evidence for each axis in AXES. The build's score is the
weighted mean of the axes that apply, times 10 (0-100); it is computed here, not by the judge.

    from judge.grade import Judge, grade
    result = grade(Judge(), prompt, build, program, out_dir)   # result["score"], result["axes"], result["steps"]

Everything the judge saw and did is kept in out_dir: the pictures, trace.json (rewritten after every turn) and
trace.html. To browse all gradings, and watch running ones: uv run python -m judge.viewer

Usage:
    uv run python -m judge.grade --run data/programs/opus_low_v2.jsonl --sample 5 --out data/judge/grade/pilot
    uv run python -m judge.grade --run data/programs/opus_low_v2.jsonl --ids ad4c50a1a1c2 --repeat 2 --out ...
    uv run python -m judge.grade --build build.json --prompt "a stone bridge" --program prog.py --out ...
--run reads a programs.generate file (id, prompt, program per row) and the builds in <run>_builds/<id>.json.
Each grading appends a row to <out>/scores.jsonl; with --repeat N every build is graded N times (test-retest).
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import random
import sys
import time
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from render.scene import CUTS, SIDES, LookError, Scene

VERSION = 2  # of the rubric below; kept in every trace. 2: stricter, after the first human labels (2026-12-06)

# key, title, weight, what it covers. "interior" may be scored null (does not apply) and is then left out.
AXES = [
    ("request", "Matches the request", 1.0,
     "Is this what was asked for? First the subject: if it reads as a different kind of thing (a temple where a "
     "cathedral was asked), score 3 or lower however well it is made. Then every element, material, colour, count "
     "and adjective the request names (\"curved\" roofs must curve). A named element counts only if a viewer "
     "would notice it without being told: one that is there but tiny or lost (eyes of two blocks on a large "
     "statue) is half missing. A build that plainly shows everything asked scores 9 even when it is plain; "
     "plainness belongs to the other axes."),
    ("structure", "Structure and form", 1.0,
     "Does it read as an intact, well-proportioned and well-developed version of the thing? Penalise holes, missing "
     "or floating parts, stray blocks, parts that do not join, and distorted proportions. Penalise simple massing "
     "too: a plain box with a roof is a 2-4 here even when nothing is broken. And penalise a subject that is small "
     "for the grid it was given, when a larger one would have had room for the shape and detail it lacks."),
    ("detail", "Detail and craft", 1.0,
     "How much is going on across the whole build, not only on its centrepiece: the base, the ground, the secondary "
     "parts and the surroundings count as much. Reward mixed, textured surfaces (several related blocks varied "
     "across a wall or a rock face), depth and trim, and parts that are blended into what they sit on. Penalise "
     "large surfaces of one block, secondary parts left plain, and things set down next to each other without "
     "transition (a ring of coral blocks dropped at the foot of a plinth). Naming a few stairs, panes and lanterns "
     "is not enough for a high score: ask how much of the build they cover."),
    ("interior", "Inside and hidden parts", 1.0,
     "The spaces you cannot see from outside, and the enclosed or hollow spaces the request asks for (rooms, but "
     "also a cave, a tunnel, a cellar). If the request asks for such a space and it is not there, score 3 or lower. "
     "For buildings: is the inside furnished and used like the place it is? A room with a floor, a few benches and "
     "one feature is nearly empty: 2-3. Look before scoring this. Give null only when the build has no enclosed "
     "space and the request does not call for one (a statue, a tree, open terrain)."),
    ("look", "Overall look", 1.0,
     "Would a player stop to look at it? Composition, palette and character as a whole. A tidy but ordinary build "
     "with nothing memorable is a 3-5; plain but pleasant is at most 6. Elements that confuse the eye (unexplained "
     "floating blocks, a square platform under a round crater) cost points."),
]
BANDS = """0-1  absent or broken
2-3  poor: crude, bare, or boring; the minimum that could be called an attempt
4-5  passable: the basics are there, but plain, or with clear flaws
6-7  good: developed and interesting, with flaws a player would notice
8-9  very good: rich and convincing, little to fault
10   flawless; rare

Be strict. These builds come from a strong model, so almost all of them are intact and on topic; that alone is worth 4-5, not 7. Before giving 7 or more on an axis, name what is impressive about it; if you can only say that things are present and nothing is wrong, the score is 5 or lower. Use the whole range: across many builds your scores on an axis should spread from 2 to 9."""

SYSTEM = f"""You grade Minecraft builds that a program generated from a player's text request. You grade one build at a time, on these axes, each from 0 to 10:

{chr(10).join(f"- {key} ({title}): {text}" for key, title, _, text in AXES)}

The same bands apply to every axis:
{BANDS}

What you are given: the request; exact facts about the build (its extent and block counts); the program that produced it, with comments removed; and five pictures of the whole build. Coordinates: +x is east, +z is south, +y is up, and y = 0 is the first layer above the ground.

Rules:
- Score only what is in the build, as the pictures and block counts show it. The program is a map for finding things (where a room or a detail should be), not evidence that they exist or look right. Names in the program prove nothing.
- Every picture is framed to fit what it shows, so size on screen says nothing about real size; use the extent in the facts. Bigger or busier is not better by itself.
- Score the axes independently: a build can match the request and be crude, or be beautiful and wrong.
- Before scoring, check what the five pictures cannot show. You have up to {{looks}} looks through the tools: view (any side, any distance), cutaway (remove one side to see a floor plan or a section), inside (stand in a room) and blocks_in (count the blocks in a box). Use them where they could change a score: enclosed spaces, small details the request names, anything that looks wrong from afar. Do not spend looks on what you can already see.
- Score interior from what a cutaway or an inside look showed you. If the build has enclosed spaces and you did not manage to see into them, say so in the evidence and score interior 3 or lower; what the program says it places inside does not count.
- Finish by calling submit once. Evidence is one or two sentences naming what you saw, including which picture or look showed it."""

TOOLS = [
    {"name": "view", "description": "A picture looking at a point from a compass side. Use it to get close to a detail or to see a face square-on.",
     "parameters": {"type": "object", "required": ["x", "y", "z", "side"], "properties": {
         "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number", "description": "the point to look at"},
         "side": {"type": "string", "enum": list(SIDES), "description": "where the camera stands relative to the point: n is north of it, looking south"},
         "pitch": {"type": "number", "description": "degrees above the horizon, -10 to 90 (default 20; 90 is straight down)"},
         "distance": {"type": "number", "description": "blocks from the point to the camera (default: far enough to see the whole build)"}}}},
    {"name": "cutaway", "description": "Remove every block beyond a position on one side, and look at what is left from that side. remove=above with y gives a floor plan seen from above; remove=south with z (or north; east/west with x) gives a section through the build.",
     "parameters": {"type": "object", "required": ["remove", "position"], "properties": {
         "remove": {"type": "string", "enum": list(CUTS)},
         "position": {"type": "integer", "description": "the y (above), z (north, south) or x (east, west) of the last layer that is kept"}}}},
    {"name": "inside", "description": "A wide picture from player eye height, standing on an empty position and looking in a compass direction. Use it inside rooms.",
     "parameters": {"type": "object", "required": ["x", "y", "z", "facing"], "properties": {
         "x": {"type": "integer"}, "y": {"type": "integer", "description": "the level the player's feet are on"}, "z": {"type": "integer"},
         "facing": {"type": "string", "enum": list(SIDES), "description": "the direction to look in"},
         "pitch": {"type": "number", "description": "degrees up (negative: down), default 0"}}}},
    {"name": "blocks_in", "description": "Count the blocks in a box, by type. Text only, no picture. Use it to settle what something is made of or whether a space is empty.",
     "parameters": {"type": "object", "required": ["x1", "y1", "z1", "x2", "y2", "z2"], "properties": {
         k: {"type": "integer"} for k in ("x1", "y1", "z1", "x2", "y2", "z2")}}},
    {"name": "submit", "description": "Give the final scores. Call it exactly once, when you have looked at what you need.",
     "parameters": {"type": "object", "required": [key for key, *_ in AXES] + ["summary"], "properties": {
         **{key: {"type": "object", "required": ["score", "evidence"], "properties": {
             "score": {"type": ["number", "null"] if key == "interior" else "number", "minimum": 0, "maximum": 10},
             "evidence": {"type": "string"}}} for key, *_ in AXES},
         "summary": {"type": "string", "description": "one sentence on the build as a whole"}}}},
]
GRIDS = {"small": 16, "medium": 32, "large": 64, "xlarge": 128}  # blocks per side, by size name
PICTURE_TOOLS = ("view", "cutaway", "inside")
PROGRAM_LIMIT = 16000  # characters of program the judge is shown


def strip_comments(source: str) -> str:
    """The program without comments and blank lines: what a comment claims must not reach the judge."""
    try:
        cuts = {}
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                cuts[tok.start[0]] = tok.start[1]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return source
    lines = []
    for n, line in enumerate(source.splitlines(), 1):
        line = (line[:cuts[n]] if n in cuts else line).rstrip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def combine(axes: dict, weights: dict | None = None) -> float | None:
    """0-100: the weighted mean of the axis scores that apply (None when a required axis is missing)."""
    total = weight_sum = 0.0
    for key, _, w, _ in AXES:
        w = (weights or {}).get(key, w)
        score = (axes.get(key) or {}).get("score")
        if score is None:
            if key != "interior":
                return None
            continue
        total += w * max(0.0, min(10.0, float(score)))
        weight_sum += w
    return round(10 * total / weight_sum, 1) if weight_sum else None


def jpeg_url(path: Path) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class Judge:
    """The model behind the judge: one chat-completions call per turn, through OpenRouter."""

    def __init__(self, model: str = "z-ai/glm-5.3-flash", effort: str = "low", max_tokens: int = 4000, client=None) -> None:
        if client is None:
            import openai

            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                sys.exit("OPENROUTER_API_KEY is not set")
            client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=5, timeout=600)
        self.client, self.model, self.effort, self.max_tokens = client, model, effort, max_tokens

    def turn(self, messages: list, force_submit: bool = False) -> dict:
        """One model turn -> {"text", "reasoning", "calls": [{"id", "name", "args"}], "message", usage numbers}."""
        resp = self.client.chat.completions.create(
            model=self.model, max_tokens=self.max_tokens, temperature=0.0, messages=messages,
            tools=[{"type": "function", "function": t} for t in TOOLS],
            tool_choice={"type": "function", "function": {"name": "submit"}} if force_submit else "auto",
            extra_body={"reasoning": {"effort": self.effort}, "usage": {"include": True}},
        )
        if not resp.choices:
            raise RuntimeError(f"empty response: {getattr(resp, 'error', None)}")
        msg = resp.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            calls.append({"id": c.id, "name": c.function.name, "args": args})
        keep = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            keep["tool_calls"] = [{"id": c.id, "type": "function",
                                   "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                  for c in msg.tool_calls]
        u = resp.usage
        return {"text": msg.content or "", "reasoning": getattr(msg, "reasoning", None) or "", "calls": calls,
                "message": keep, "tokens_in": getattr(u, "prompt_tokens", 0) or 0,
                "tokens_out": getattr(u, "completion_tokens", 0) or 0, "cost": float(getattr(u, "cost", 0.0) or 0.0)}


def run_tool(scene: Scene, name: str, args: dict) -> tuple[str, Path | None]:
    """Carry out one look. Returns the text for the judge and, for a picture, its path. Raises LookError."""
    try:
        if name == "view":
            path, caption = scene.view((args["x"], args["y"], args["z"]), args["side"], args.get("pitch", 20.0),
                                       args.get("distance"))
        elif name == "cutaway":
            path, caption = scene.cutaway(args["remove"], args["position"])
        elif name == "inside":
            path, caption = scene.inside(args["x"], args["y"], args["z"], args["facing"], args.get("pitch", 0.0))
        elif name == "blocks_in":
            return scene.blocks_in(*(args[k] for k in ("x1", "y1", "z1", "x2", "y2", "z2"))), None
        else:
            raise LookError(f"there is no tool called {name}")
    except (KeyError, TypeError, ValueError) as e:
        if isinstance(e, LookError):
            raise
        raise LookError(f"bad arguments for {name}: {e}") from None
    return caption, path


def read_scores(args: dict) -> dict:
    axes = {}
    for key, *_ in AXES:
        v = args.get(key)
        if isinstance(v, dict):
            score = v.get("score")
            axes[key] = {"score": float(score) if isinstance(score, (int, float)) else None,
                         "evidence": str(v.get("evidence") or "")}
        elif isinstance(v, (int, float)):  # a bare number instead of {score, evidence}
            axes[key] = {"score": float(v), "evidence": ""}
    return axes


def grade(judge: Judge, prompt: str, build: dict, program: str, out_dir: Path, looks: int = 4,
          weights: dict | None = None, renderer: str = "auto", size: int = 768, meta: dict | None = None,
          grid: int | None = None) -> dict:
    """Grade one build. Returns {"score" (0-100 or None), "axes", "summary", "steps", "looks", "cost", ...}."""
    out_dir = Path(out_dir)
    t0 = time.time()
    steps: list[dict] = []
    usage = {"turns": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0}
    result = {"score": None, "axes": {}, "summary": "", "error": None}
    with Scene(build, out_dir, size=size, renderer=renderer) as scene:
        overview = scene.overview()
        code = strip_comments(program or "")
        if len(code) > PROGRAM_LIMIT:
            code = code[:PROGRAM_LIMIT] + "\n... (the rest of the program is cut off)"
        room = f"\nThe program was given a grid of {grid} x {grid} x {grid} blocks to build in." if grid else ""
        intro = (f"Request: {prompt}\n\nFacts about the build:\n{scene.facts()}{room}\n\n"
                 f"The program (comments removed):\n```python\n{code}\n```\n\nFive pictures of the whole build follow.")
        content = [{"type": "text", "text": intro}]
        for label, path in overview:
            content += [{"type": "text", "text": f"The build {label}:"},
                        {"type": "image_url", "image_url": {"url": jpeg_url(path)}}]
        messages = [{"role": "system", "content": SYSTEM.replace("{looks}", str(looks))},
                    {"role": "user", "content": content}]
        steps.append({"type": "given", "text": intro, "images": [[label, path.name] for label, path in overview]})

        def snapshot(status: str) -> dict:
            """The trace so far, also written to trace.json so judge.viewer can follow a grading as it runs."""
            trace = {**(meta or {}), "prompt": prompt, "model": judge.model, "rubric": VERSION, "renderer": scene.renderer,
                     "status": status, **result,
                     "looks": used, **{k: round(v, 6) if isinstance(v, float) else v for k, v in usage.items()},
                     "seconds": round(time.time() - t0, 1), "steps": steps}
            part = out_dir / "trace.json.tmp"
            part.write_text(json.dumps(trace, indent=1))
            part.replace(out_dir / "trace.json")
            return trace

        used = failed = 0
        snapshot("running")
        for turn in range(looks + 4):  # looks, a few failed or text-only turns, and the submit
            last = turn == looks + 3 or used >= looks
            try:
                out = judge.turn(messages, force_submit=last)
            except Exception as e:  # noqa: BLE001 - the grading fails, the caller decides what that is worth
                result["error"] = f"{type(e).__name__}: {e}"
                break
            usage["turns"] += 1
            for k in ("tokens_in", "tokens_out", "cost"):
                usage[k] += out[k]
            messages.append(out["message"])
            if out["text"] or out["reasoning"]:
                steps.append({"type": "thinking", "text": out["text"], "reasoning": out["reasoning"]})
            if not out["calls"]:
                messages.append({"role": "user", "content": "Use a tool to look, or call submit with your scores."})
                snapshot("running")
                continue
            pictures, submitted = [], False
            for call in out["calls"]:
                name, args = call["name"], call["args"]
                step = {"type": "look", "tool": name, "args": args}
                if args is None:
                    reply = "The arguments were not valid JSON."
                elif name == "submit":
                    axes = read_scores(args)
                    score = combine(axes, weights)
                    if score is None:
                        reply = "A score is missing: every axis needs {score, evidence}; only interior may be null."
                    else:
                        result.update(score=score, axes=axes, summary=str(args.get("summary") or ""))
                        step, reply, submitted = {"type": "submit", "axes": axes, "summary": result["summary"]}, "Recorded.", True
                elif used >= looks:
                    reply = f"You have used all {looks} looks. Call submit now."
                else:
                    try:
                        reply, path = run_tool(scene, name, args)
                        used += 1
                        if path is not None:
                            step["image"] = path.name
                            pictures.append((reply, path))
                        reply += f" ({looks - used} look{'s' if looks - used != 1 else ''} left.)"
                    except LookError as e:  # the judge asked for something impossible: tell it; the first two are free
                        failed += 1
                        used += failed > 2
                        reply = f"That did not work: {e}." + (f" ({looks - used} looks left.)" if failed > 2 else "")
                    except RuntimeError as e:
                        reply = f"The renderer failed ({e}); score from what you have."
                step["result"] = reply
                steps.append(step)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": reply})
            snapshot("running")
            if submitted:
                break
            if pictures:  # tool results are text only: the pictures follow in a user message
                content = []
                for caption, path in pictures:
                    content += [{"type": "text", "text": caption}, {"type": "image_url", "image_url": {"url": jpeg_url(path)}}]
                messages.append({"role": "user", "content": content})
        else:
            result["error"] = "the judge never submitted scores"
        trace = snapshot("done")
    (out_dir / "trace.html").write_text(trace_html(trace))
    return trace


# ---- showing a trace --------------------------------------------------------------------------------------------

def trace_text(trace: dict) -> str:
    """A trace as plain text, for the terminal."""
    lines = [f"REQUEST  {trace['prompt']}", f"JUDGE    {trace['model']}, pictures from the {trace['renderer']} renderer"]
    n = 0
    for s in trace["steps"]:
        if s["type"] == "given":
            lines.append(f"GIVEN    facts, the program and {len(s['images'])} pictures: " + ", ".join(i[1] for i in s["images"]))
        elif s["type"] == "thinking":
            text = " ".join((s["text"] or s["reasoning"]).split())
            lines.append(f"THINKS   {text[:600]}{'...' if len(text) > 600 else ''}")
        elif s["type"] == "look":
            n += 1
            args = ", ".join(f"{k}={v}" for k, v in (s["args"] or {}).items())
            lines.append(f"LOOK {n}   {s['tool']}({args})")
            lines.append(f"         -> {s['result']}" + (f"  [{s['image']}]" if s.get("image") else ""))
        elif s["type"] == "submit":
            for key, title, *_ in AXES:
                a = s["axes"].get(key) or {}
                score = "n/a" if a.get("score") is None else f"{a['score']:g}"
                lines.append(f"SCORE    {title:24s} {score:>4}   {a.get('evidence', '')}")
            lines.append(f"SUMMARY  {s['summary']}")
    if trace.get("error"):
        lines.append(f"ERROR    {trace['error']}")
    lines.append(f"TOTAL    {trace['score']} / 100   ({trace['looks']} looks, {trace['turns']} turns, "
                 f"{trace['tokens_in']} tokens in, {trace['tokens_out']} out, ${trace['cost']:.4f}, {trace['seconds']} s)")
    return "\n".join(lines)


def trace_html(trace: dict) -> str:
    """A trace as a page, with the pictures (they sit next to it in the same folder)."""
    e = html.escape
    img = lambda name, cap="": f'<figure><img src="{e(name)}" loading="lazy"><figcaption>{e(cap)}</figcaption></figure>'  # noqa: E731
    body = [f"<h1>{e(str(trace['score']))} / 100</h1><p class=req>{e(trace['prompt'])}</p>",
            f"<p class=meta>{e(trace['model'])} · {e(trace['renderer'])} renderer · {trace['looks']} looks · "
            f"{trace['turns']} turns · {trace['tokens_in']} tokens in, {trace['tokens_out']} out · "
            f"${trace['cost']:.4f} · {trace['seconds']} s</p>"]
    if trace.get("error"):
        body.append(f"<p class=err>{e(trace['error'])}</p>")
    for s in trace["steps"]:
        if s["type"] == "given":
            body.append("<section><h2>Given</h2><div class=row>" + "".join(img(n, c) for c, n in s["images"]) +
                        f"</div><details><summary>Facts and program</summary><pre>{e(s['text'])}</pre></details></section>")
        elif s["type"] == "thinking":
            body.append(f"<section><h2>Judge</h2><p>{e(s['text'] or s['reasoning'])}</p></section>")
        elif s["type"] == "look":
            args = ", ".join(f"{k}={v}" for k, v in (s["args"] or {}).items())
            body.append(f"<section><h2>Look: {e(s['tool'])}({e(args)})</h2><p>{e(s['result'])}</p>" +
                        (f"<div class=row>{img(s['image'])}</div>" if s.get("image") else "") + "</section>")
        elif s["type"] == "submit":
            rows = "".join(f"<tr><td>{e(title)}</td><td class=n>{'n/a' if (a := s['axes'].get(key) or {}).get('score') is None else format(a['score'], 'g')}</td>"
                           f"<td>{e(a.get('evidence', ''))}</td></tr>" for key, title, *_ in AXES)
            body.append(f"<section><h2>Scores</h2><table>{rows}</table><p>{e(s['summary'])}</p></section>")
    css = ("body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}"
           "h1{margin:0}h2{font-size:1rem;margin:0 0 .4rem}.req{font-size:1.1rem}.meta{color:#666}.err{color:#b00}"
           "section{border-top:1px solid #ddd;padding:1rem 0}.row{display:flex;flex-wrap:wrap;gap:8px}"
           "figure{margin:0;width:340px}img{width:100%;border:1px solid #ccc}figcaption{font-size:.8rem;color:#666}"
           "pre{white-space:pre-wrap;background:#f6f6f6;padding:1rem;font-size:12px}table{border-collapse:collapse}"
           "td{padding:.3rem .8rem .3rem 0;vertical-align:top;border-bottom:1px solid #eee}.n{font-weight:600;text-align:right}")
    return f"<!doctype html><meta charset=utf-8><title>Judge trace</title><style>{css}</style>{''.join(body)}"


# ---- command line -----------------------------------------------------------------------------------------------

def load_jobs(args) -> list[dict]:
    if args.build:
        if not args.prompt:
            sys.exit("--build needs --prompt")
        return [{"id": args.build.stem, "prompt": args.prompt, "build": args.build, "size": args.grid,
                 "grid": GRIDS.get(args.grid),
                 "program": args.program.read_text() if args.program else ""}]
    builds = args.builds_dir or args.run.with_name(args.run.stem + "_builds")
    rows = [r for r in map(json.loads, args.run.open()) if r.get("program") and (builds / f"{r['id']}.json").exists()]
    if args.ids:
        rows = [r for r in rows if r["id"] in set(args.ids)]
    elif args.sample:
        rows = random.Random(args.seed).sample(rows, min(args.sample, len(rows)))
    return [{"id": r["id"], "prompt": r["prompt"], "build": builds / f"{r['id']}.json", "program": r["program"],
             "size": r.get("size"), "grid": r.get("max_edge") or GRIDS.get(r.get("size"))}
            for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="a programs.generate file; builds are read from <run>_builds/")
    src.add_argument("--build", type=Path, help="one build JSON file (needs --prompt)")
    ap.add_argument("--builds-dir", type=Path)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt")
    ap.add_argument("--program", type=Path)
    ap.add_argument("--grid", choices=("small", "medium", "large", "xlarge"), help="with --build: the size it was asked at")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--looks", type=int, default=4, help="how many times the judge may look around")
    ap.add_argument("--repeat", type=int, default=1, help="grade every build this many times")
    ap.add_argument("--weights", default="", help="axis weights, e.g. request=2,interior=0.5 (default: all 1)")
    ap.add_argument("--renderer", default="auto", choices=("auto", "node", "soft"))
    ap.add_argument("--size", type=int, default=768, help="pixels per side of each picture")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quiet", action="store_true", help="print one line per grading instead of the trace")
    args = ap.parse_args()

    weights = {k: float(v) for k, v in (kv.split("=") for kv in args.weights.split(",") if kv)}
    unknown = set(weights) - {key for key, *_ in AXES}
    if unknown:
        sys.exit(f"unknown axis in --weights: {', '.join(sorted(unknown))}")
    jobs = [(j, n) for j in load_jobs(args) for n in range(args.repeat)]
    if not jobs:
        sys.exit("nothing to grade")
    judge = Judge(args.model, args.effort)
    args.out.mkdir(parents=True, exist_ok=True)

    def one(item) -> dict:
        job, n = item
        name = job["id"] if args.repeat == 1 else f"{job['id']}_r{n + 1}"
        try:
            trace = grade(judge, job["prompt"], json.loads(job["build"].read_text()), job["program"],
                          args.out / name, args.looks, weights, args.renderer, args.size,
                          {"id": job["id"], "size": job.get("size")}, job.get("grid"))
        except Exception as e:  # noqa: BLE001 - one bad build must not stop the rest
            trace = {"score": None, "error": f"{type(e).__name__}: {e}", "axes": {}, "looks": 0, "cost": 0.0}
        return {"id": job["id"], "run": n + 1, "dir": name, **trace}

    total = 0.0
    with ThreadPoolExecutor(max(1, args.jobs)) as ex, (args.out / "scores.jsonl").open("a") as f:
        for row in ex.map(one, jobs):
            total += row.get("cost") or 0.0
            f.write(json.dumps({k: v for k, v in row.items() if k != "steps"}) + "\n")
            f.flush()
            if args.quiet or "steps" not in row:
                axes = " ".join(f"{k}={'n/a' if (v.get('score')) is None else format(v['score'], 'g')}" for k, v in row["axes"].items())
                print(f"{row['dir']}: {row['score']}  {axes}  {row.get('error') or ''}", flush=True)
            else:
                print(f"\n=== {row['dir']} ({args.out / row['dir'] / 'trace.html'})\n{trace_text(row)}", flush=True)
    print(f"\n{len(jobs)} gradings, ${total:.4f}; rows in {args.out / 'scores.jsonl'}")


if __name__ == "__main__":
    main()
