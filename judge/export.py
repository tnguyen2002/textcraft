"""Write the judge trace viewer (judge/viewer.py) as one self-contained HTML file that opens without a server.

    uv run python -m judge.export --out judge_traces.html              # every grading under data/judge/grade
    uv run python -m judge.export --root data/judge/grade/v2 --no-labels

Every trace and picture is inside the file (pictures as JPEG to keep it small). Labelling works the same, but
the labels are kept in the reader's own browser (localStorage), not on disk: "Export my labels" in the list
header downloads them as labels.jsonl, one label per line, in the format judge/viewer.py writes. The labels
already on disk are included as the starting state unless --no-labels is given.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from judge.grade import AXES
from judge.viewer import PAGE, read_label, summary

IMG_LINE = "img.src = `/files/${dir.split('/').map(encodeURIComponent).join('/')}/${encodeURIComponent(name)}`"

SHIM = r"""<script>
// Stand-in for judge/viewer.py's server: the traces and pictures are in this file, labels in localStorage.
const DATA = __DATA__, IMAGES = DATA.images, KEY = 'judge-labels:' + DATA.id
let LABELS; try { LABELS = JSON.parse(localStorage.getItem(KEY)) } catch (e) {}
LABELS = LABELS || DATA.labels
const keep = () => { try { localStorage.setItem(KEY, JSON.stringify(LABELS)) } catch (e) {} }
function cleanLabel (dir, body) {
  const axes = {}; let empty = !String(body.notes || '').trim(), total = 0, weights = 0, filled = true
  for (const [key, , w] of DATA.axes) {
    const a = (body.axes || {})[key] || {}, na = !!a.na && key === 'interior'
    const score = na || typeof a.score !== 'number' || !isFinite(a.score) ? null : Math.max(0, Math.min(10, a.score))
    axes[key] = { score, na, comment: String(a.comment || '').trim().slice(0, 4000) }
    if (score != null || na || axes[key].comment) empty = false
    if (score != null) { total += w * score; weights += w } else if (!na) filled = false
  }
  if (empty) return null
  const t = JSON.parse(DATA.traces[dir]), d = new Date(), p = n => String(n).padStart(2, '0')
  return { axes, notes: String(body.notes || '').trim().slice(0, 20000), score: filled && weights ? Math.round(100 * total / weights) / 10 : null,
    judge_score: t.score == null ? null : t.score, judge_axes: Object.fromEntries(Object.entries(t.axes || {}).map(([k, v]) => [k, (v || {}).score == null ? null : v.score])),
    prompt: t.prompt, size: t.size, model: t.model, dir,
    updated: `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}` }
}
function saveLabel (dir, text) {
  let body = {}; try { body = JSON.parse(text) } catch (e) {}
  const label = dir in DATA.traces ? cleanLabel(dir, body) : null
  if (label) LABELS[dir] = label; else delete LABELS[dir]
  keep(); return label
}
const reply = (value, raw) => Promise.resolve(new Response(raw ? value : JSON.stringify(value), { status: 200, headers: { 'Content-Type': 'application/json' } }))
window.fetch = (url, opts) => {
  const u = new URL(url, 'http://local/'), dir = u.searchParams.get('dir')
  if (u.pathname === '/api/list') return reply(DATA.rows.map(r => ({ ...r, labelled: r.dir in LABELS, my_score: (LABELS[r.dir] || {}).score ?? null })))
  if (u.pathname === '/api/trace' && dir in DATA.traces) return reply(DATA.traces[dir], true)
  if (u.pathname === '/api/label') return reply(opts && opts.method === 'POST' ? saveLabel(dir, opts.body) : LABELS[dir] || null)
  return Promise.resolve(new Response('not found', { status: 404 }))
}
navigator.sendBeacon = (url, blob) => { blob.text().then(text => saveLabel(new URL(url, 'http://local/').searchParams.get('dir'), text)); return true }
window.addEventListener('DOMContentLoaded', () => {
  const b = document.createElement('button'); b.textContent = 'Export my labels'; b.style.marginTop = '8px'
  b.onclick = () => {
    const lines = Object.keys(LABELS).sort().map(k => JSON.stringify(LABELS[k]) + '\n')
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(lines, { type: 'application/x-ndjson' })); a.download = 'labels.jsonl'; a.click()
  }
  document.querySelector('aside header').append(b)
})
</script>
"""


def jpeg_uri(path: Path, quality: int, edge: int) -> str:
    from PIL import Image

    out, img = io.BytesIO(), Image.open(path).convert("RGB")
    img.thumbnail((edge, edge), Image.LANCZOS)  # only ever shrinks
    img.save(out, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def export(root: Path, labels: bool = True, quality: int = 72, edge: int = 512) -> str:
    rows, traces, images, mine = [], {}, {}, {}
    for p in sorted(root.rglob("trace.json")):
        row = summary(root, p)
        if not row or row["status"] == "running":
            continue
        trace = json.loads(p.read_text())
        rows.append(row)
        traces[row["dir"]] = json.dumps(trace)
        names = [name for s in trace.get("steps", []) for _, name in s.get("images") or []]
        names += [s["image"] for s in trace.get("steps", []) if s.get("image")]
        for name in dict.fromkeys(names):
            if (p.parent / name).is_file():
                images[f"{row['dir']}/{name}"] = jpeg_uri(p.parent / name, quality, edge)
        if labels and (label := read_label(p.parent)):
            mine[row["dir"]] = label
    rows.sort(key=lambda r: -r["mtime"])
    data = {"id": root.name, "axes": [[k, title, w] for k, title, w, *_ in AXES], "rows": rows, "traces": traces,
            "images": images, "labels": mine}
    assert IMG_LINE in PAGE and "<script>" in PAGE, "judge/viewer.py's page changed: update judge/export.py"
    page = PAGE.replace("__AXES__", json.dumps([[k, title] for k, title, *_ in AXES]))
    page = page.replace(IMG_LINE, "img.src = IMAGES[dir + '/' + name] || ''")
    page = page.replace("setInterval(tick, 2000)", "setInterval(tick, 60000)")  # nothing changes behind a static page
    shim = SHIM.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    return page.replace("<script>", shim + "<script>", 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/judge/grade"))
    ap.add_argument("--out", type=Path, default=Path("judge_traces.html"))
    ap.add_argument("--no-labels", action="store_true", help="leave out the labels already on disk")
    ap.add_argument("--quality", type=int, default=72, help="JPEG quality of the embedded pictures")
    ap.add_argument("--edge", type=int, default=512, help="longest side of the embedded pictures, in pixels")
    args = ap.parse_args()
    page = export(args.root.resolve(), labels=not args.no_labels, quality=args.quality, edge=args.edge)
    args.out.write_text(page)
    print(f"wrote {args.out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
