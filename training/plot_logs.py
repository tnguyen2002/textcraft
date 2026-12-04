"""Plot Halo loss curves from saved Modal logs as one HTML page (Chart.js from a CDN, no Python deps).

Halo prints a dict per logging step ({'loss': ...}) and per eval ({'eval_loss': ...}); this pulls them out of
each log and draws one chart per metric with a line per run. Rerun while a job is training to refresh.

Usage:
    uv run python -m training.plot_logs data/dpo/r3/train.log data/dpo/r4/train.log --out render/out/loss_curves.html
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

METRICS = [  # (key, title, from eval lines?)
    ("loss", "Train loss", False),
    ("eval_loss", "Held-out loss (lower is better)", True),
    ("rewards/accuracies", "Train preference accuracy", False),
    ("eval_rewards/accuracies", "Held-out preference accuracy (higher is better)", True),
    ("rewards/margins", "Train reward margin (chosen − rejected)", False),
    ("eval_rewards/margins", "Held-out reward margin", True),
    ("logps/chosen", "Log-prob of chosen replies (should not slide far down)", False),
    ("grad_norm", "Gradient norm", False),
]


def parse(path: Path, log_every: int, eval_every: int) -> dict[str, list[tuple[int, float]]]:
    text = path.read_text(errors="replace")
    train, evals = [], []
    for m in re.finditer(r"\{'(?:loss|eval_loss)'[^{}]*\}", text):
        try:
            d = {k: float(v) for k, v in ast.literal_eval(m.group(0)).items() if isinstance(v, (str, int, float))}
        except (ValueError, SyntaxError):
            continue
        (evals if "eval_loss" in d else train).append(d)
    out: dict[str, list[tuple[int, float]]] = {}
    for i, d in enumerate(train):  # logging_first_step logs step 1, then every log_every steps
        step = 1 if i == 0 else i * log_every
        for k, v in d.items():
            out.setdefault(k, []).append((step, v))
    for j, d in enumerate(evals):
        for k, v in d.items():
            out.setdefault(k, []).append(((j + 1) * eval_every, v))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--log-every", type=int, default=2, help="logging_steps (2 for DPO, 5 for SFT)")
    ap.add_argument("--eval-every", type=int, default=25, help="eval_steps (25 for DPO, 50 for SFT)")
    ap.add_argument("--smooth", type=int, default=5, help="rolling mean window over train log points (1 = raw)")
    ap.add_argument("--out", type=Path, default=Path("render/out/loss_curves.html"))
    args = ap.parse_args()

    runs = {}
    for p in args.logs:
        name = p.parent.name + ("" if p.stem == "train" else f" ({p.stem})")
        runs[name] = parse(p, args.log_every, args.eval_every)
        for k, pts in runs[name].items():
            if not k.startswith("eval_") and args.smooth > 1:
                w = args.smooth
                runs[name][k] = [(x, sum(v for _, v in pts[max(0, i - w + 1):i + 1]) / len(pts[max(0, i - w + 1):i + 1]))
                                 for i, (x, _) in enumerate(pts)]
    charts = []
    for key, title, _ in METRICS:
        series = {n: r[key] for n, r in runs.items() if r.get(key)}
        if series:
            charts.append({"title": title, "series": series})
    colors = ["#2a6fdb", "#e0663a", "#2e9e5b", "#9b51e0", "#c9a227", "#d64f8a"]
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Loss curves</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#fff;color:#222}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}}
.card{{border:1px solid #ddd;border-radius:8px;padding:12px}} h1{{font-size:20px}} h2{{font-size:14px;margin:0 0 8px}}</style>
</head><body><h1>Halo training curves</h1><p>{', '.join(runs)} · x axis = optimizer step · train curves are a rolling mean of {args.smooth} log points (each point is one fresh batch of 32 pairs, so raw values are noisy)</p><div class="grid" id="g"></div>
<script>const charts={json.dumps(charts)};const colors={json.dumps(colors)};
for(const c of charts){{const card=document.createElement('div');card.className='card';
card.innerHTML='<h2>'+c.title+'</h2><canvas></canvas>';document.getElementById('g').appendChild(card);
new Chart(card.querySelector('canvas'),{{type:'line',data:{{datasets:Object.entries(c.series).map(([n,pts],i)=>({{label:n,
data:pts.map(([x,y])=>({{x,y}})),borderColor:colors[i%colors.length],backgroundColor:colors[i%colors.length],
pointRadius:pts.length<10?3:0,borderWidth:2,tension:0.2}}))}},
options:{{animation:false,scales:{{x:{{type:'linear',title:{{display:true,text:'step'}}}}}},interaction:{{mode:'nearest',intersect:false}}}}}});}}
</script></body></html>"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html)
    print(f"{len(charts)} charts for {len(runs)} runs -> {args.out}")


if __name__ == "__main__":
    main()
