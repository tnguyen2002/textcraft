"""The renderer client (render/client.py) and, where a WebGL context is available, the node renderer itself."""

from __future__ import annotations

import json
import os
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from render import client
from render.client import PNG, VIEWER, find_node, render_builds, render_sheet

# A stand-in for `node render.js --out <dir> --skip-existing <build.json>...` that follows the renderer's
# protocol; what it does with a build is given by the build's "fake" key.
FAKE_NODE = r'''#!SHEBANG
import json, os, sys, time
args = sys.argv[2:]
out = args[args.index("--out") + 1]
files = [a for a in args if a.endswith(".json")]
failed = 0
for f in files:
    name = os.path.basename(f)[:-5]
    how = json.load(open(f)).get("fake", "ok")
    if how == "fail":
        print(f"FAILED {name}: empty build (no blocks)", file=sys.stderr); failed += 1; continue
    if how == "crash":
        print("Trace: something\n    at somewhere", file=sys.stderr)
        print("FATAL cannot create a WebGL context", file=sys.stderr); sys.exit(1)
    if how == "hang":
        time.sleep(60)
    if how == "garbage":
        open(os.path.join(out, name + ".png"), "wb").write(b"not a png"); continue
    if how == "warn":
        print(f'WARN {name}: unknown block "nope", left out', file=sys.stderr)
    open(os.path.join(out, name + ".png"), "wb").write(b"\x89PNG\r\n\x1a\n" + name.encode())
sys.exit(2 if failed else 0)
'''


@pytest.fixture
def fake_node(tmp_path, monkeypatch):
    path = tmp_path / "fake-node"
    path.write_text(FAKE_NODE.replace("SHEBANG", sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("TEXTCRAFT_NODE", str(path))
    return path


def test_find_node_prefers_the_env_var_and_the_newest_nvm_22(tmp_path, monkeypatch):
    monkeypatch.setenv("TEXTCRAFT_NODE", "/somewhere/node")
    assert find_node() == "/somewhere/node"
    monkeypatch.delenv("TEXTCRAFT_NODE")
    monkeypatch.setattr(client.os.path, "exists", lambda p: False)  # no Homebrew node@22
    monkeypatch.setattr(client.Path, "home", lambda: tmp_path)
    assert find_node() == "node"
    for v in ("v22.9.0", "v22.19.0", "v22.2.1", "v20.1.0"):
        (tmp_path / ".nvm" / "versions" / "node" / v / "bin").mkdir(parents=True)
        (tmp_path / ".nvm" / "versions" / "node" / v / "bin" / "node").touch()
    assert find_node().endswith("v22.19.0/bin/node")  # by version number, not as text (where v22.9 sorts last)


def test_render_sheet_returns_the_png_and_keeps_a_copy(fake_node, tmp_path):
    keep = tmp_path / "deep" / "dir" / "sheet.png"
    data = render_sheet({"fake": "ok"}, keep)
    assert data.startswith(PNG) and keep.read_bytes() == data
    assert [p.name for p in keep.parent.iterdir()] == ["sheet.png"]  # no temporary file left next to it


def test_render_sheet_raises_with_the_renderers_reason(fake_node, tmp_path):
    keep = tmp_path / "sheet.png"
    with pytest.raises(RuntimeError, match=r"empty build \(no blocks\)"):
        render_sheet({"fake": "fail"}, keep)
    with pytest.raises(RuntimeError, match="cannot create a WebGL context"):
        render_sheet({"fake": "crash"}, keep)
    with pytest.raises(RuntimeError, match="wrote no image"):
        render_sheet({"fake": "garbage"}, keep)  # a file that is not a PNG is not passed on as a render
    assert not keep.exists()


def test_render_sheet_kills_a_hung_renderer(fake_node):
    t0 = time.time()
    with pytest.raises(RuntimeError, match="timed out after 1 s"):
        render_sheet({"fake": "hang"}, timeout=1)
    assert time.time() - t0 < 30


def test_render_sheet_reports_a_missing_node(monkeypatch, tmp_path):
    monkeypatch.setenv("TEXTCRAFT_NODE", str(tmp_path / "no-such-node"))
    with pytest.raises(RuntimeError, match="cannot run"):
        render_sheet({"fake": "ok"})


def test_render_sheet_passes_warnings_on(fake_node, capfd):
    assert render_sheet({"fake": "warn"}).startswith(PNG)
    assert 'unknown block "nope"' in capfd.readouterr().err


def test_render_builds_reports_each_failure_and_keeps_going(fake_node, tmp_path):
    paths = []
    for name, how in [("a", "ok"), ("b", "fail"), ("c", "ok"), ("d", "crash"), ("e", "ok")]:
        paths.append(tmp_path / f"{name}.json")
        paths[-1].write_text(json.dumps({"fake": how}))
    errors: dict = {}
    failed = render_builds(paths, tmp_path / "out", chunk=2, errors=errors, quiet=True)  # chunks: ab, cd, e
    assert sorted(failed) == ["b", "d"]
    assert "empty build" in errors["b"] and "WebGL" in errors["d"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.png", "c.png", "e.png"]


def test_concurrent_render_sheets_are_limited(fake_node, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    running, peak = [0], [0]
    real = client.render_builds

    def counted(*a, **k):
        running[0] += 1
        peak[0] = max(peak[0], running[0])
        try:
            time.sleep(0.05)
            return real(*a, **k)
        finally:
            running[0] -= 1

    monkeypatch.setattr(client, "render_builds", counted)
    with ThreadPoolExecutor(12) as ex:
        assert all(d.startswith(PNG) for d in ex.map(lambda _: render_sheet({"fake": "ok"}), range(24)))
    assert 1 <= peak[0] <= client.JOBS


# ---- the real renderer: needs Node 22, `npm install` in render/viewer and a WebGL context ----

def _webgl() -> bool:
    if not (VIEWER / "node_modules").exists():
        return False
    try:
        p = subprocess.run([find_node(), "-e", "process.exit(require('gl')(8, 8) ? 0 : 1)"], cwd=VIEWER,
                           capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return p.returncode == 0


webgl = pytest.mark.skipif(not _webgl(), reason="no WebGL context here (Node 22 + render/viewer `npm install` + a GUI session)")
FLOOR = [[x, 0, z, 0] for x in range(6) for z in range(6)]


def _size(png: bytes) -> tuple[int, int]:
    return struct.unpack(">II", png[16:24])


def _pixels(png: bytes):
    Image = pytest.importorskip("PIL.Image")
    import io
    return Image.open(io.BytesIO(png)).convert("RGB")


@webgl
def test_real_render_gives_a_five_view_sheet_with_the_build_in_every_view():
    png = render_sheet({"palette": ["stone", "red_wool"], "blocks": FLOOR + [[2, y, 2, 1] for y in range(1, 6)]})
    assert png.startswith(PNG) and _size(png) == (3 * 512 + 12, 2 * 512 + 6)
    im = _pixels(png)
    sky = im.getpixel((2, 2))
    for i in range(5):  # each view: sky in the corner, the build (not sky) in the middle
        x0, y0 = (i % 3) * 518, (i // 3) * 518
        assert im.getpixel((x0 + 2, y0 + 2)) == sky
        assert im.getpixel((x0 + 256, y0 + 256)) != sky
    assert im.getpixel((2 * 518 + 256, 518 + 256)) == (255, 255, 255)  # the sixth cell is empty


@webgl
def test_real_render_fails_clearly_on_an_empty_or_malformed_build():
    with pytest.raises(RuntimeError, match="empty build"):
        render_sheet({"palette": [], "blocks": []})
    with pytest.raises(RuntimeError, match="empty build"):
        render_sheet({"palette": ["air"], "blocks": [[0, 0, 0, 0]]})
    with pytest.raises(RuntimeError, match="outside the palette"):
        render_sheet({"palette": ["stone"], "blocks": [[0, 0, 0, 3]]})
    with pytest.raises(RuntimeError, match="not a build"):
        render_sheet({"palette": ["stone"]})


@webgl
def test_real_render_leaves_out_unknown_blocks_and_ignores_bad_properties(capfd):
    good = render_sheet({"palette": ["stone", "oak_stairs"], "blocks": FLOOR + [[2, 1, 2, 1]]})
    capfd.readouterr()
    odd = render_sheet({"palette": ["stone", "oak_stairs[facing=up,colour=red]", "not_a_block"],
                        "blocks": FLOOR + [[2, 1, 2, 1], [3, 1, 3, 2]]})
    err = capfd.readouterr().err
    assert 'unknown block "not_a_block"' in err and "facing=up" in err and "colour=red" in err
    # the bad stairs are drawn as default stairs (not as whatever block that state number belongs to), and the
    # unknown block neither shows nor widens the frame
    a, b = _pixels(good), _pixels(odd)
    differing = sum(1 for p, q in zip(a.getdata(), b.getdata()) if p != q)
    assert differing < 200


@webgl
def test_real_render_draws_beds_and_chests():
    plain = _pixels(render_sheet({"palette": ["stone"], "blocks": FLOOR}))
    for block in ("red_bed[part=foot]", "chest", "oak_sign", "white_banner", "skeleton_skull"):
        im = _pixels(render_sheet({"palette": ["stone", block], "blocks": FLOOR + [[2, 1, 2, 1]]}))
        assert sum(1 for p, q in zip(plain.getdata(), im.getdata()) if p != q) > 300, block
