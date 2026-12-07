"""Six sample teacher outputs (plan + program), one per content type, from Opus 5.5 at low effort.
    uv run python scratch/plan_samples.py      -> data/pilot/plan_samples/opus_low.jsonl and .md
"""
import asyncio, json, random
from pathlib import Path
from programs.generate import AnthropicBackend, extract_program
from mc.server import request_text, grid_of, time_limit_of
from dsl import execute

rows = [json.loads(l) for l in open("data/prompts/v2/train.jsonl")]
rng = random.Random(7)
pick = [rng.choice([r for r in rows if r["kind"] == k and r["size"] == s])
        for k, s in [("scene", "large"), ("structure", "medium"), ("creature", "large"), ("terrain", "xlarge"),
                     ("redstone", "medium"), ("player", "xlarge")]]
b = AnthropicBackend("claude-opus-5-5", "low")
out = Path("data/pilot/plan_samples"); out.mkdir(parents=True, exist_ok=True)
done = []

async def one(r):
    rep = await b.call([{"role": "user", "content": request_text(r)}])
    prog = extract_program(rep.text); g = grid_of(r["max_edge"])
    res = await asyncio.to_thread(execute, prog, size=g, time_limit=time_limit_of(g))
    plan = rep.text.split("```")[0].strip()
    done.append({**r, "reply": rep.text, "program": prog, "ok": res["ok"], "stats": res["stats"],
                 "error": res["error"], "out_tokens": rep.usage["output"], "cost": rep.cost})
    print(r["kind"], r["size"], "ok" if res["ok"] else res["error"], "| blocks", res["stats"].get("blocks"),
          "| plan words", len(plan.split()), "| program lines", len(prog.splitlines()),
          "| out tokens", rep.usage["output"], "| $", rep.cost)

async def main():
    await asyncio.gather(*(one(r) for r in pick))
    (out / "opus_low.jsonl").write_text("".join(json.dumps(d) + "\n" for d in done))
    (out / "opus_low.md").write_text("\n\n".join(
        f"# {d['kind']} / {d['size']}\n\n**Request:** {d['prompt']}\n\n{d['reply']}" for d in done))

asyncio.run(main())
