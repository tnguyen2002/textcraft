"""Pilot: run the same prompts through several candidate teachers, one shot each, and compare.

For every (teacher, prompt): one reply, no repair round; the program is executed, checked by the filters and
rendered. Writes results.jsonl (one row per teacher and prompt, with the program), the renders, and an
index.html that shows each prompt's builds side by side.

    uv run python -m programs.pilot_teachers --out data/pilot/teachers_v1
    uv run python -m programs.pilot_teachers --out data/pilot/teachers_v1 --teachers opus-low,deepseek-flash

Teachers (name: backend):
    opus-low, opus-medium   Claude Opus 5.5 through the Anthropic API (ANTHROPIC_API_KEY)
    deepseek-flash          deepseek/deepseek-v4.1-flash-1017 through OpenRouter (OPENROUTER_API_KEY)
    muse-spark-open         meta/muse-spark-open through OpenRouter
Finished (teacher, prompt) pairs are skipped on a rerun.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dsl import execute
from filters import check_build
from mc.server import SIZES, ClaudeBackend, add_bed_heads, grid_of, load_env_file, request_text, time_limit_of
from programs.generate import OpenRouterBackend, extract_program
from render.client import render_sheet

# (type, size, prompt): the part of the proposed data mix the old prompt set does not cover
NEW = [
    ("scene", "large", "A dragon coiled around a ruined castle tower, wings half-spread, its tail knocking stones from the wall."),
    ("scene", "large", "A kraken dragging a three-masted galleon under, tentacles wrapped around the hull and the mainmast snapped."),
    ("scene", "large", "A crashed airship in a jungle clearing, its envelope torn and draped over the trees, vines growing through the gondola."),
    ("scene", "large", "A stone bridge broken in the middle, a wagon stopped at the edge and the fallen span lying in the river below."),
    ("scene", "large", "a viking longship run aground on rocks below a burning watchtower"),
    ("scene", "large", "A wizard's tower split by lightning, the top half leaning and held up only by giant vines."),
    ("scene", "large", "A giant sword plunged into a hilltop, with a ruined chapel built around the blade."),
    ("scene", "large", "A lighthouse on a sea stack with a wrecked fishing boat on the rocks and a rope bridge to the cliff."),
    ("scene", "xlarge", "A walled hill town under siege: a breached gate, two siege towers against the wall and a trebuchet in the field."),
    ("scene", "xlarge", "A sunken temple in a lake, half its columns standing above the water, with a causeway of stepping stones leading to it."),
    ("scene", "xlarge", "A colossal tree with a village in its branches, rope bridges between the platforms and a waterfall pouring from a hollow in the trunk."),
    ("scene", "xlarge", "a castle on the back of a giant turtle walking through shallow water"),
    ("creature", "large", "A phoenix rising from a ring of fire, wings fully spread, built in orange, red and gold."),
    ("creature", "large", "a giant octopus statue wrapped around a lighthouse"),
    ("creature", "large", "A stone lion statue seated on a stepped plinth, one paw raised on a sphere, weathered and mossy."),
    ("creature", "xlarge", "A sea serpent arching out of the water three times, its head rearing over a small rocky island."),
    ("terrain", "large", "A monastery clinging to a cliff face, with stairs cut into the rock and a waterfall falling past it."),
    ("terrain", "large", "A floating island torn from the ground, roots and rock hanging below, a windmill on top and a chain anchoring it to the crater."),
    ("terrain", "xlarge", "A volcano with a dwarven forge built into the crater and lava channels running down to a quenching pool."),
    ("terrain", "xlarge", "mount olympus, with greek temples near the top and a path winding up"),
    ("terrain", "xlarge", "A canyon with a river at the bottom, cliff dwellings cut into one wall and a rope bridge across the top."),
    ("redstone", "medium", "A cottage with a secret: a button by the fireplace opens a 2x2 piston door to a hidden room."),
    ("redstone", "medium", "A street lamp row along a cobbled road; one lever at the end switches all the lamps on."),
    ("redstone", "large", "A lighthouse on a storm-battered rock; pull the lever at the door and the lamp at the top lights."),
    ("redstone", "large", "A castle gatehouse with a moat and a drawbridge that pistons retract when you flip a lever inside."),
    ("redstone", "large", "A wizard's library with a bookshelf wall that slides open onto a hidden staircase when you step on a pressure plate."),
    ("player", "large", "a heroic statue of a knight fighting a dragon"),
    ("player", "large", "pirate ship"),
    ("player", "xlarge", "a huge medieval castle on a mountain"),
    ("player", "xlarge", "ancient egyptian city with pyramids and a sphinx"),
]
OLD = {"small": 5, "medium": 8, "large": 7}  # single structures from data/prompts/eval.jsonl

TEACHERS = {
    "opus-low": ("claude", {"effort": "low"}),
    "opus-medium": ("claude", {"effort": "medium"}),
    "deepseek-flash": ("openrouter", {"model": "deepseek/deepseek-v4.1-flash-1017", "quantizations": ["fp8", "fp4"]}),
    "muse-spark-open": ("openrouter", {"model": "meta/muse-spark-open", "quantizations": None}),
}
WORKERS = {"claude": 5, "openrouter": 8}


def prompts(seed: int = 0) -> list[dict]:
    rows = [json.loads(l) for l in open("data/prompts/eval.jsonl")]
    rng = random.Random(seed)
    out = []
    for size, n in OLD.items():
        pool = [r for r in rows if r["size"] == size]
        seen: set = set()
        rng.shuffle(pool)
        for r in pool:  # one per category first, so the sample is spread out
            if r["category"] not in seen and len([o for o in out if o["size"] == size]) < n:
                seen.add(r["category"])
                out.append({"id": f"old-{r['id'][:8]}", "type": "structure", "size": size, "prompt": r["prompt"]})
    out += [{"id": f"new-{k:02d}", "type": t, "size": s, "prompt": p} for k, (t, s, p) in enumerate(NEW)]
    return [{**r, "max_edge": SIZES[r["size"]]} for r in out]


class Claude:
    def __init__(self, effort: str) -> None:
        self.backend = ClaudeBackend(effort=effort)

    def __call__(self, text: str) -> dict:
        r = self.backend.generate([{"role": "user", "content": text}], 1, 1.0, 0.05, 0)
        return {"text": r["texts"][0], "output_tokens": r["tokens"][0], "cost": r["cost_usd"]}


class OpenRouter:
    """programs.generate.OpenRouterBackend (async) behind a blocking call, on one event loop in a thread."""

    def __init__(self, model: str, quantizations) -> None:
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.backend = asyncio.run_coroutine_threadsafe(self._make(model, quantizations), self.loop).result()

    @staticmethod
    async def _make(model: str, quantizations):
        return OpenRouterBackend(model, "medium", quantizations)

    def __call__(self, text: str) -> dict:
        reply = asyncio.run_coroutine_threadsafe(self.backend.call([{"role": "user", "content": text}]), self.loop).result()
        return {"text": reply.text, "output_tokens": reply.usage["output"], "reasoning_tokens": reply.usage["reasoning"],
                "cost": reply.cost, "stop": reply.stop, "provider": reply.provider}


def run_one(name: str, call, rec: dict, out: Path) -> dict:
    row = {"teacher": name, **rec, "ok": False, "passed": False, "rendered": False}
    t0 = time.time()
    try:
        r = call(request_text(rec))
        row.update({k: v for k, v in r.items() if k != "text"})
        row["seconds"] = round(time.time() - t0, 1)
        prog = extract_program(r["text"])
        row["program"] = prog
        if prog is None:
            row["error"] = "NoCode: no code block"
            return row
        grid = grid_of(rec["max_edge"])
        res = execute(prog, size=grid, time_limit=time_limit_of(grid))
        row["warnings"] = res.get("stats", {}).get("warnings", 0)
        if not res["ok"]:
            row["error"] = f"{res['error']['type']}: {res['error']['message']}"[:200]
            return row
        if not res["build"]["blocks"]:
            row["error"] = "Empty: the program placed no blocks"
            return row
        chk = check_build(res["build"], rec["max_edge"], res["stats"].get("clipped", 0))
        row.update(ok=True, passed=chk["pass"], reasons=chk["reasons"], blocks=len(res["build"]["blocks"]),
                   lines=len(prog.splitlines()))
        try:
            render_sheet(add_bed_heads(res["build"]), out / "renders" / name / f"{rec['id']}.png")
            row["rendered"] = True
        except Exception as e:  # a render failure is not the teacher's
            row["render_error"] = f"{type(e).__name__}: {e}"[:200]
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:300]
        row.setdefault("seconds", round(time.time() - t0, 1))
    return row


def summarise(rows: list[dict], names: list[str]) -> str:
    lines = [f"{'teacher':16s} {'n':>3s} {'ran':>4s} {'pass':>4s} {'0warn':>5s} {'$/ex':>7s} {'$ total':>7s} {'s/ex':>5s} {'lines':>5s}"]
    for name in names:
        rs = [r for r in rows if r["teacher"] == name]
        if not rs:
            continue
        ok = [r for r in rs if r["ok"]]
        cost = sum(r.get("cost") or 0 for r in rs)
        lines.append(f"{name:16s} {len(rs):3d} {len(ok):4d} {sum(r['passed'] for r in rs):4d} "
                     f"{sum(1 for r in ok if not r.get('warnings')):5d} {cost / len(rs):7.3f} {cost:7.2f} "
                     f"{sum(r.get('seconds') or 0 for r in rs) / len(rs):5.0f} "
                     f"{sum(r['lines'] for r in ok) / max(len(ok), 1):5.0f}")
    return "\n".join(lines)


def gallery(rows: list[dict], recs: list[dict], names: list[str], out: Path) -> None:
    by = {(r["teacher"], r["id"]): r for r in rows}
    h = ['<!doctype html><meta charset="utf-8"><title>Teacher pilot</title><style>body{font:14px system-ui;margin:20px;'
         'background:#111;color:#eee}table{border-collapse:collapse;width:100%}td{vertical-align:top;padding:6px;'
         f'width:{100 // len(names)}%}}img{{width:100%;border-radius:4px}}h3{{margin:28px 0 2px}}.m{{color:#aaa;'
         'font-size:12px}.bad{color:#f88}pre{white-space:pre-wrap}</style><h1>Teacher pilot</h1>'
         f'<pre>{html.escape(summarise(rows, names))}</pre>']
    for rec in recs:
        h.append(f"<h3>[{rec['type']} · {rec['size']}] {html.escape(rec['prompt'])}</h3><table><tr>")
        for name in names:
            r = by.get((name, rec["id"]))
            if r is None:
                h.append(f"<td><b>{name}</b><div class=m>not run</div></td>")
                continue
            meta = f"${r.get('cost') or 0:.3f} · {r.get('seconds', 0):.0f} s"
            if r["ok"]:
                meta += f" · {r['blocks']} blocks · {r['lines']} lines · filters {'ok' if r['passed'] else r['reasons']}"
                meta += f" · {r['warnings']} skipped calls" if r.get("warnings") else ""
                body = (f"<img loading=lazy src='renders/{name}/{rec['id']}.png'>" if r["rendered"]
                        else f"<div class=bad>render failed: {html.escape(r.get('render_error', ''))}</div>")
            else:
                body = f"<div class=bad>{html.escape(r.get('error', 'failed'))}</div>"
            h.append(f"<td><b>{name}</b><div class=m>{html.escape(meta)}</div>{body}</td>")
        h.append("</tr></table>")
    (out / "index.html").write_text("\n".join(h))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/pilot/teachers_v1")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (smoke test)")
    args = ap.parse_args()
    load_env_file()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs, names = prompts()[:args.limit], args.teachers.split(",")
    path = out / "results.jsonl"
    rows = [json.loads(l) for l in path.open()] if path.exists() else []
    done, lock = {(r["teacher"], r["id"]) for r in rows}, threading.Lock()

    def teacher(name: str) -> None:
        kind, opts = TEACHERS[name]
        call = Claude(**opts) if kind == "claude" else OpenRouter(**opts)
        todo = [r for r in recs if (name, r["id"]) not in done]

        def work(rec: dict) -> None:
            row = run_one(name, call, rec, out)
            with lock:
                rows.append(row)
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{name:16s} {rec['id']} {rec['size']:6s} {'ok ' if row['ok'] else 'FAIL'} "
                      f"{row.get('error') or row.get('blocks')}", flush=True)

        with ThreadPoolExecutor(WORKERS[kind]) as ex:
            list(ex.map(work, todo))

    threads = [threading.Thread(target=teacher, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    gallery(rows, recs, names, out)
    print("\n" + summarise(rows, names) + f"\n\ngallery: {out / 'index.html'}")


if __name__ == "__main__":
    main()
