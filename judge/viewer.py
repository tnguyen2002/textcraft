"""A local page for reading judge traces (judge/grade.py), including gradings that are still running.

    uv run python -m judge.viewer                      # http://127.0.0.1:8777, every trace under data/judge/grade
    uv run python -m judge.viewer --root data/judge/grade/pilot --port 9000

The list on the left is every grading folder under --root (newest first; filter by text). The right side is one
grading: its score, the axes, and each step in order with the pictures the judge was given or asked for. The page
asks for news every two seconds, so a grading shows up when it starts and fills in turn by turn.

It is also where you label: next to each of the judge's axis scores you can enter your own score and a comment,
plus notes on the whole grading. Labels save as you type, to label.json in the grading's folder:
    {"axes": {"request": {"score": 7, "comment": "..."}, "interior": {"score": null, "na": true, ...}, ...},
     "notes": "...", "score": 68.0 (your total, or null until every axis is filled), "judge_score": 72.0,
     "judge_axes": {...}, "prompt": ..., "size": "large", "model": ..., "dir": ..., "updated": "2026-12-06T19:02:11"}
and every label is also collected, one per line, in <root>/labels.jsonl (rewritten on each save).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from judge.grade import AXES, combine

_cache: dict[Path, tuple[float, dict]] = {}


def summary(root: Path, path: Path) -> dict | None:
    """One list row for a trace.json (cached until the file changes)."""
    try:
        mtime = path.stat().st_mtime
        if path not in _cache or _cache[path][0] != mtime:
            t = json.loads(path.read_text())
            _cache[path] = (mtime, {
                "dir": str(path.parent.relative_to(root)), "size": t.get("size"), "prompt": t.get("prompt", ""), "model": t.get("model", ""),
                "score": t.get("score"), "status": t.get("status", "done"), "error": t.get("error"),
                "looks": t.get("looks", 0), "cost": t.get("cost", 0.0), "seconds": t.get("seconds"), "mtime": mtime,
                "axes": {k: (v or {}).get("score") for k, v in (t.get("axes") or {}).items()}})
        return _cache[path][1]
    except (OSError, ValueError):  # being written, or gone
        return None


_write = threading.Lock()


def read_label(folder: Path) -> dict | None:
    try:
        return json.loads((folder / "label.json").read_text())
    except (OSError, ValueError):
        return None


def clean_label(body: dict) -> dict:
    """What the page sent, reduced to the label's fields: a 0-10 score or none per axis, comments, notes."""
    axes = {}
    for key, *_ in AXES:
        a = (body.get("axes") or {}).get(key) or {}
        score = a.get("score")
        score = max(0.0, min(10.0, float(score))) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
        na = bool(a.get("na")) and key == "interior"
        axes[key] = {"score": None if na else score, "na": na, "comment": str(a.get("comment") or "").strip()[:4000]}
    return {"axes": axes, "notes": str(body.get("notes") or "").strip()[:20000]}


def is_empty(label: dict) -> bool:
    return not label["notes"] and all(a["score"] is None and not a["na"] and not a["comment"] for a in label["axes"].values())


def save_label(root: Path, folder: Path, body: dict) -> dict | None:
    """Write (or, when everything was cleared, remove) a grading's label.json and refresh <root>/labels.jsonl."""
    label = clean_label(body)
    with _write:
        if is_empty(label):
            (folder / "label.json").unlink(missing_ok=True)
            label = None
        else:
            trace = json.loads((folder / "trace.json").read_text())
            filled = all(a["score"] is not None or a["na"] for a in label["axes"].values())
            label.update(score=combine(label["axes"]) if filled else None, judge_score=trace.get("score"),
                         judge_axes={k: (v or {}).get("score") for k, v in (trace.get("axes") or {}).items()},
                         prompt=trace.get("prompt"), size=trace.get("size"), model=trace.get("model"), dir=str(folder.relative_to(root)),
                         updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
            part = folder / "label.json.tmp"
            part.write_text(json.dumps(label, indent=1))
            part.replace(folder / "label.json")
        every = sorted((l for p in root.rglob("label.json") if (l := read_label(p.parent))), key=lambda l: l.get("dir", ""))
        part = root / "labels.jsonl.tmp"
        part.write_text("".join(json.dumps(l) + "\n" for l in every))
        part.replace(root / "labels.jsonl")
    return label


def inside(root: Path, rel: str) -> Path | None:
    """root/rel, or None when that would leave root."""
    path = (root / rel).resolve()
    return path if path == root or root in path.parents else None


class Handler(BaseHTTPRequestHandler):
    root: Path

    def log_message(self, *args) -> None:
        pass

    def send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if kind.startswith(("application/json", "text/html")) else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path == "/":
            return self.send(200, PAGE.replace("__AXES__", json.dumps([[k, title] for k, title, *_ in AXES])).encode(),
                             "text/html; charset=utf-8")
        if url.path == "/api/list":
            rows = []
            for p in self.root.rglob("trace.json"):
                if r := summary(self.root, p):
                    label = read_label(p.parent)
                    rows.append({**r, "labelled": label is not None, "my_score": (label or {}).get("score")})
            rows.sort(key=lambda r: -r["mtime"])
            return self.send(200, json.dumps(rows).encode(), "application/json")
        if url.path == "/api/trace":
            path = inside(self.root, parse_qs(url.query).get("dir", [""])[0] + "/trace.json")
            if path and path.is_file():
                return self.send(200, path.read_bytes(), "application/json")
        if url.path == "/api/label":
            path = inside(self.root, parse_qs(url.query).get("dir", [""])[0] + "/trace.json")
            if path and path.is_file():
                return self.send(200, json.dumps(read_label(path.parent)).encode(), "application/json")
        if url.path.startswith("/files/"):
            path = inside(self.root, unquote(url.path[len("/files/"):]))
            if path and path.is_file() and path.suffix in (".png", ".jpg"):
                return self.send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "image/png")
        self.send(404, b"not found", "text/plain")


    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        path = inside(self.root, parse_qs(url.query).get("dir", [""])[0] + "/trace.json")
        if url.path != "/api/label" or not path or not path.is_file():
            return self.send(404, b"not found", "text/plain")
        if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):  # only this page may write
            return self.send(403, b"forbidden", "text/plain")
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 1 << 20)))
            label = save_label(self.root, path.parent, body if isinstance(body, dict) else {})
        except (ValueError, OSError) as e:
            return self.send(400, str(e).encode(), "text/plain")
        self.send(200, json.dumps(label).encode(), "application/json")


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Judge traces</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --bg:#f7f6f3; --panel:#fff; --ink:#1d1d1b; --dim:#6b6a66; --line:#e2e0da; --accent:#2f6f4f; --warn:#b4541a; --bad:#a8322d; --tool:#eef3f0; }
@media (prefers-color-scheme: dark) { :root { --bg:#161715; --panel:#1f201e; --ink:#eceae4; --dim:#9b9a94; --line:#33342f; --accent:#6fbf94; --warn:#e0975c; --bad:#e2736c; --tool:#232a26; } }
* { box-sizing:border-box } html,body { height:100%; margin:0 }
body { font:14px/1.5 ui-sans-serif,system-ui,sans-serif; background:var(--bg); color:var(--ink); display:grid; grid-template-columns:360px 1fr }
aside { border-right:1px solid var(--line); display:flex; flex-direction:column; min-height:0; background:var(--panel) }
aside header { padding:14px 14px 10px; border-bottom:1px solid var(--line) }
aside h1 { font-size:15px; margin:0 0 8px; letter-spacing:.01em }
input { width:100%; padding:7px 9px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--ink); font:inherit }
#stats { color:var(--dim); font-size:12px; margin-top:8px; font-variant-numeric:tabular-nums }
#list { overflow:auto; flex:1 }
.row { display:grid; grid-template-columns:46px 1fr; gap:10px; padding:10px 14px; border-bottom:1px solid var(--line); cursor:pointer }
.row:hover { background:var(--bg) } .row.on { background:var(--tool); box-shadow:inset 3px 0 var(--accent) }
.num { font-size:19px; font-weight:650; font-variant-numeric:tabular-nums; text-align:right; line-height:1.2 }
.row .p { display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden }
.sub { color:var(--dim); font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
.live { color:var(--warn) } .err { color:var(--bad) }
.dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--warn); margin-right:5px; animation:pulse 1s infinite alternate }
@keyframes pulse { to { opacity:.25 } }
@media (prefers-reduced-motion: reduce) { .dot { animation:none } }
main { overflow:auto; min-height:0; padding:26px 34px 80px }
.wrap { max-width:1080px }
.empty { color:var(--dim); margin-top:20vh; text-align:center }
.top { display:grid; grid-template-columns:auto 1fr; gap:26px; align-items:start }
.big { font-size:60px; font-weight:700; line-height:1; font-variant-numeric:tabular-nums } .big small { font-size:17px; color:var(--dim); font-weight:500 }
.req { font-size:17px; line-height:1.45; margin:0 0 6px; text-wrap:pretty }
.meta { color:var(--dim); font-size:12.5px; font-variant-numeric:tabular-nums }
.axes { margin:22px 0 6px; display:grid; gap:0 }
.axis { display:grid; grid-template-columns:170px 110px 30px 1fr; gap:6px 12px; align-items:start; padding:11px 0; border-top:1px solid var(--line) }
.axis .mine { grid-column:1/-1; display:grid; grid-template-columns:170px 152px 1fr; gap:12px; align-items:center }
.axis .mine label { color:var(--dim); font-size:12px; text-align:right }
.score { display:flex; gap:6px; align-items:center }
.score input[type=number] { width:68px; text-align:right; font-variant-numeric:tabular-nums; font-weight:650 }
.score .na { display:flex; gap:4px; align-items:center; color:var(--dim); font-size:12px; white-space:nowrap }
.score .na input { width:auto }
.changed input[type=number] { border-color:var(--warn) }
textarea { width:100%; padding:7px 9px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--ink); font:inherit; resize:vertical; min-height:34px }
input:focus-visible, textarea:focus-visible, button:focus-visible { outline:2px solid var(--accent); outline-offset:1px }
.labelbar { display:flex; gap:12px; align-items:center; margin:18px 0 0; flex-wrap:wrap }
.labelbar h2 { margin:0 }
button { font:inherit; padding:5px 11px; border:1px solid var(--line); border-radius:6px; background:var(--panel); color:var(--ink); cursor:pointer }
button:hover { border-color:var(--accent) }
#saved { color:var(--dim); font-size:12px; margin-left:auto; font-variant-numeric:tabular-nums }
.mytotal { font-size:13px } .mytotal b { font-size:17px; font-variant-numeric:tabular-nums }
.size { display:inline-block; font-size:11px; font-weight:650; text-transform:uppercase; letter-spacing:.05em; padding:0 6px; border-radius:4px; background:var(--line); color:var(--ink); margin-right:6px }
.big-size { font-size:12px; padding:2px 8px; margin:0 0 8px }
.tag { display:inline-block; font-size:11px; padding:0 6px; border-radius:9px; border:1px solid var(--accent); color:var(--accent); margin-left:6px }
.num small { display:block; font-size:11px; font-weight:500; color:var(--accent) }
.bar { height:8px; margin-top:7px; background:var(--line); border-radius:4px; overflow:hidden } .bar i { display:block; height:100%; background:var(--accent) }
.axis b { font-variant-numeric:tabular-nums; text-align:right } .axis .ev { color:var(--dim); font-size:13px }
h2 { font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:var(--dim); margin:30px 0 10px }
.step { display:grid; grid-template-columns:30px 1fr; gap:12px; padding:14px 0; border-top:1px solid var(--line) }
.n { color:var(--dim); font-variant-numeric:tabular-nums; font-size:12px; padding-top:2px }
.kind { font-size:12px; font-weight:650; text-transform:uppercase; letter-spacing:.06em; color:var(--dim); margin-bottom:4px }
.call { font:13px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace; background:var(--tool); padding:6px 9px; border-radius:6px; display:inline-block }
.res { margin:6px 0 0; color:var(--dim) } .res.bad { color:var(--warn) }
.think { white-space:pre-wrap; text-wrap:pretty; max-width:78ch }
.pics { display:flex; flex-wrap:wrap; gap:10px; margin-top:10px }
figure { margin:0 } figure img { display:block; width:196px; height:196px; object-fit:cover; border:1px solid var(--line); border-radius:6px; cursor:zoom-in; background:var(--line) }
figure.one img { width:420px; height:420px } figcaption { font-size:12px; color:var(--dim); margin-top:3px; max-width:196px }
details { margin-top:10px } summary { cursor:pointer; color:var(--dim); font-size:13px }
pre { white-space:pre-wrap; font:12px/1.5 ui-monospace,Menlo,monospace; background:var(--panel); border:1px solid var(--line); padding:12px; border-radius:6px; max-height:480px; overflow:auto }
#zoom { position:fixed; inset:0; background:rgba(0,0,0,.86); display:none; align-items:center; justify-content:center; cursor:zoom-out; z-index:9 }
#zoom img { max-width:94vw; max-height:94vh; image-rendering:auto }
@media (max-width: 860px) { body { grid-template-columns:1fr; grid-template-rows:38vh 1fr } aside { border-right:0; border-bottom:1px solid var(--line) } main { padding:18px } .axis { grid-template-columns:1fr 90px 30px } .axis .ev { grid-column:1/-1 } .axis .mine { grid-template-columns:1fr } .axis .mine label { text-align:left } .top { grid-template-columns:1fr } figure.one img { width:100%; height:auto } }
</style>
<aside><header><h1>Judge traces</h1><input id="q" placeholder="Filter by request, size, folder or model" aria-label="Filter gradings"><div id="stats"></div></header><div id="list"></div></aside>
<main><div class="wrap" id="view"><p class="empty">Pick a grading on the left.</p></div></main>
<div id="zoom"><img alt=""></div>
<script>
const AXES = __AXES__, $ = s => document.querySelector(s)
let rows = [], open = location.hash.slice(1) ? decodeURIComponent(location.hash.slice(1)) : null, shown = ''
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e }
const fmt = v => v == null ? 'n/a' : (+v).toFixed(Number.isInteger(+v) ? 0 : 1)

function drawList () {
  const q = $('#q').value.toLowerCase(), list = $('#list')
  const hit = rows.filter(r => !q || (r.prompt + ' ' + r.dir + ' ' + r.model + ' ' + (r.size || '')).toLowerCase().includes(q))
  const done = hit.filter(r => r.score != null)
  $('#stats').textContent = `${hit.length} gradings · ${hit.filter(r => r.my_score != null).length} labelled` + (done.length ? ` · mean ${(done.reduce((a, r) => a + r.score, 0) / done.length).toFixed(1)} · $${hit.reduce((a, r) => a + (r.cost || 0), 0).toFixed(3)}` : '')
  list.replaceChildren(...hit.map(r => {
    const row = el('div', 'row' + (r.dir === open ? ' on' : ''))
    const num = el('div', 'num', r.status === 'running' ? '…' : r.score == null ? '–' : fmt(r.score))
    if (r.status === 'running') num.classList.add('live'); else if (r.score == null) num.classList.add('err')
    if (r.my_score != null) num.append(el('small', '', 'me ' + fmt(r.my_score)))
    const body = el('div'); body.append(el('div', 'p', r.prompt))
    const sub = el('div', 'sub'); if (r.status === 'running') sub.append(el('span', 'dot'))
    if (r.size) sub.append(el('span', 'size', r.size))
    sub.append(`${r.dir} · ${r.model.split('/').pop()} · ${r.looks} looks`)
    if (r.labelled) sub.append(el('span', 'tag', r.my_score != null ? 'labelled' : 'notes'))
    body.append(sub)
    row.append(num, body); row.onclick = () => go(r.dir)
    return row
  }))
}

function pic (dir, name, caption, one) {
  const f = el('figure', one ? 'one' : ''), img = el('img')
  img.src = `/files/${dir.split('/').map(encodeURIComponent).join('/')}/${encodeURIComponent(name)}`; img.alt = caption || name; img.loading = 'lazy'
  img.onclick = () => { $('#zoom img').src = img.src; $('#zoom').style.display = 'flex' }
  f.append(img); if (caption) f.append(el('figcaption', '', caption)); return f
}

function drawTrace (t, dir) {
  const v = $('#view'), top = el('div', 'top'), right = el('div')
  const big = el('div', 'big', t.status === 'running' ? '…' : t.score == null ? '–' : fmt(t.score)); big.append(el('small', '', ' / 100'))
  right.append(el('p', 'req', t.prompt))
  if (t.size) right.append(el('span', 'size big-size', t.size + ' build'))
  right.append(el('div', 'meta', `${dir} · ${t.model} · ${t.renderer} renderer · ${t.looks} looks · ${t.turns} turns · ${t.tokens_in} tokens in, ${t.tokens_out} out · $${(t.cost || 0).toFixed(4)} · ${t.seconds} s` + (t.status === 'running' ? ' · running' : '')))
  if (t.error) right.append(el('div', 'meta err', t.error))
  top.append(big, right)
  const out = [top]
  const editor = el('div'); editor.id = 'label'; out.push(editor)
  out.push(el('h2', '', 'What the judge did'))
  let n = 0
  for (const s of t.steps) {
    if (s.type === 'submit') continue
    const step = el('div', 'step'), body = el('div'); step.append(el('div', 'n', String(++n)), body)
    if (s.type === 'given') {
      body.append(el('div', 'kind', 'Given'), el('div', '', 'The request, facts about the build, the program without comments, and five pictures.'))
      const pics = el('div', 'pics'); for (const [cap, name] of s.images) pics.append(pic(dir, name, cap)); body.append(pics)
      const d = el('details'); d.append(el('summary', '', 'Facts and program as the judge saw them'), el('pre', '', s.text)); body.append(d)
    } else if (s.type === 'thinking') {
      body.append(el('div', 'kind', 'Judge'), el('div', 'think', s.text || s.reasoning))
    } else {
      const args = Object.entries(s.args || {}).map(([k, val]) => `${k}=${val}`).join(', ')
      body.append(el('div', 'kind', s.image ? 'Look' : s.tool === 'blocks_in' ? 'Count' : 'Look (no picture)'), el('span', 'call', `${s.tool}(${args})`))
      body.append(el('p', 'res' + (/did not work|used all|not valid|failed/.test(s.result || '') ? ' bad' : ''), s.result || ''))
      if (s.image) { const pics = el('div', 'pics'); pics.append(pic(dir, s.image, '', true)); body.append(pics) }
    }
    out.push(step)
  }
  const y = $('main').scrollTop, old = $('#label')
  const keep = old && old.dataset.dir === dir && old.dataset.done === String(t.status !== 'running')  // keep what is being typed
  v.replaceChildren(...out.map(e => e === editor && keep ? old : e))
  $('main').scrollTop = y
  if (!keep) drawLabel(t, dir)
}

// ---- labelling: my score and comment per axis, notes on the whole grading; saved as it is typed
let label = null, saveTimer = null, saving = Promise.resolve()
const blank = () => ({ axes: Object.fromEntries(AXES.map(([k]) => [k, { score: null, na: false, comment: '' }])), notes: '' })
const myTotal = () => {
  let sum = 0, n = 0
  for (const [k] of AXES) { const a = label.axes[k]; if (a.na) continue; if (a.score == null) return null; sum += a.score; n++ }
  return n ? Math.round(100 * sum / n) / 10 : null
}

async function drawLabel (t, dir) {
  const box = $('#label'); box.dataset.dir = dir; box.dataset.done = String(t.status !== 'running')
  let got = null
  try { got = await (await fetch('/api/label?dir=' + encodeURIComponent(dir))).json() } catch (e) {}
  if (open !== dir || !box.isConnected) return
  label = blank()
  if (got) { for (const [k] of AXES) Object.assign(label.axes[k], got.axes[k] || {}); label.notes = got.notes || '' }
  const bar = el('div', 'labelbar'), total = el('span', 'mytotal'), saved = el('span'); saved.id = 'saved'
  const accept = el('button', '', 'Copy the judge\u2019s scores'), clear = el('button', '', 'Clear my label')
  bar.append(el('h2', '', 'Scores'), total, accept, clear, saved)
  const axes = el('div', 'axes'), inputs = {}
  const refresh = () => {
    const m = myTotal()
    total.replaceChildren('My total ', el('b', '', m == null ? '–' : fmt(m)), ` · judge ${t.score == null ? '–' : fmt(t.score)}`)
    for (const [k] of AXES) {
      const a = label.axes[k], j = (t.axes[k] || {}).score, i = inputs[k]
      i.row.classList.toggle('changed', a.na ? j != null : a.score != null && a.score !== j)
      i.num.disabled = a.na
    }
  }
  const changed = () => { refresh(); saved.textContent = 'Saving…'; clearTimeout(saveTimer); saveTimer = setTimeout(() => save(dir), 500) }
  for (const [key, title] of AXES) {
    const j = (t.axes || {})[key] || {}, a = label.axes[key], row = el('div', 'axis'), barEl = el('div', 'bar'), fill = el('i')
    fill.style.width = (j.score == null ? 0 : j.score * 10) + '%'; barEl.append(fill)
    row.append(el('div', '', title), barEl, el('b', '', t.axes && key in t.axes ? fmt(j.score) : '–'), el('div', 'ev', j.evidence || ''))
    const mine = el('div', 'mine'), lab = el('label', '', 'My score'), score = el('div', 'score'), num = el('input'), note = el('textarea')
    num.type = 'number'; num.min = 0; num.max = 10; num.step = 0.5; num.id = 'my_' + key; lab.htmlFor = num.id
    num.placeholder = j.score == null ? '0–10' : fmt(j.score); num.value = a.score == null ? '' : a.score
    num.oninput = () => { const v = num.value === '' ? null : Math.max(0, Math.min(10, +num.value)); a.score = Number.isFinite(v) ? v : null; changed() }
    score.append(num)
    if (key === 'interior') {
      const na = el('label', 'na'), cb = el('input'); cb.type = 'checkbox'; cb.checked = a.na
      cb.onchange = () => { a.na = cb.checked; if (a.na) { a.score = null; num.value = '' } changed() }
      na.append(cb, 'does not apply'); score.append(na); inputs[key] = { row, num, cb }
    } else inputs[key] = { row, num }
    note.rows = 1; note.placeholder = 'Why (optional)'; note.value = a.comment; note.setAttribute('aria-label', 'My comment on ' + title)
    note.oninput = () => { a.comment = note.value; changed() }
    mine.append(lab, score, note); row.append(mine); axes.append(row)
  }
  const notes = el('textarea'); notes.rows = 3; notes.placeholder = 'Notes on this grading as a whole: what the judge missed or got wrong, what it should have looked at'
  notes.value = label.notes; notes.setAttribute('aria-label', 'Notes on the whole grading'); notes.oninput = () => { label.notes = notes.value; changed() }
  accept.onclick = () => {
    for (const [k] of AXES) {
      const j = (t.axes[k] || {}).score, a = label.axes[k]
      if (!(k in (t.axes || {}))) continue
      a.na = k === 'interior' && j == null; a.score = j == null ? null : j
      inputs[k].num.value = a.score == null ? '' : a.score; if (inputs[k].cb) inputs[k].cb.checked = a.na
    }
    changed()
  }
  clear.onclick = () => { label = blank(); save(dir).then(() => drawLabel(t, dir)) }
  box.replaceChildren(bar, axes, ...(t.summary ? [el('p', 'meta', 'Judge: ' + t.summary)] : []), notes)
  saved.textContent = got ? 'Saved ' + (got.updated || '').replace('T', ' ') : 'Not labelled yet'
  refresh()
}

function save (dir) {
  clearTimeout(saveTimer); saveTimer = null
  const body = JSON.stringify(label)
  saving = saving.then(async () => {
    try {
      const r = await fetch('/api/label?dir=' + encodeURIComponent(dir), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body })
      if (!r.ok) throw new Error(await r.text())
      const got = await r.json(), s = $('#saved')
      if (s && open === dir) s.textContent = got ? 'Saved ' + got.updated.replace('T', ' ') : 'Not labelled yet'
      const row = rows.find(x => x.dir === dir); if (row) { row.labelled = !!got; row.my_score = got ? got.score : null; drawList() }
    } catch (e) { const s = $('#saved'); if (s) s.textContent = 'Not saved: ' + e.message }
  })
  return saving
}
function go (dir) {
  if (saveTimer && open) save(open)   // do not lose what was typed in the last half second
  open = dir; location.hash = encodeURIComponent(open); shown = ''; drawList(); loadTrace(); $('main').scrollTop = 0
}
window.addEventListener('beforeunload', () => { if (saveTimer && open) navigator.sendBeacon('/api/label?dir=' + encodeURIComponent(open), new Blob([JSON.stringify(label)], { type: 'application/json' })) })

async function loadTrace () {
  if (!open) return
  try {
    const text = await (await fetch('/api/trace?dir=' + encodeURIComponent(open))).text()
    if (text !== shown) { shown = text; drawTrace(JSON.parse(text), open) }
  } catch (e) {}
}
async function tick () {
  try {
    rows = await (await fetch('/api/list')).json()
    if (!open && rows.length) open = rows[0].dir
    drawList(); await loadTrace()
  } catch (e) { $('#stats').textContent = 'The viewer is not answering.' }
}
$('#q').oninput = drawList
$('#zoom').onclick = () => { $('#zoom').style.display = 'none' }
document.onkeydown = e => {
  if (e.key === 'Escape') $('#zoom').style.display = 'none'
  if ((e.key === 'j' || e.key === 'k') && !/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) {
    const i = rows.findIndex(r => r.dir === open), next = rows[i + (e.key === 'j' ? 1 : -1)]
    if (next) go(next.dir)
  }
}
tick(); setInterval(tick, 2000)
</script></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/judge/grade"))
    ap.add_argument("--port", type=int, default=8777)
    args = ap.parse_args()
    Handler.root = args.root.resolve()
    if not Handler.root.is_dir():
        raise SystemExit(f"{args.root} is not a folder")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"judge traces from {args.root}: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
