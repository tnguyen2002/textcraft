"""The look-around tools (render/scene.py, render/soft.py) and the judge loop (judge/grade.py), without a model."""

import json

import numpy as np
import pytest
from PIL import Image

from judge.grade import AXES, combine, grade, strip_comments
from render.scene import LookError, Scene
from render.soft import SoftServer, box, colours

# a 7x5x7 stone room (walls, floor, roof) with a door gap, a lantern inside, on a wider grass pad
PALETTE = ["stone", "lantern", "oak_slab[type=top]", "grass_block"]


def room() -> dict:
    blocks = [[x, 0, z, 3] for x in range(0, 12) for z in range(0, 12)]
    for x in range(2, 9):
        for z in range(2, 9):
            for y in range(1, 6):
                edge = x in (2, 8) or z in (2, 8) or y == 5
                if edge and not (x == 5 and z == 8 and y in (1, 2)):
                    blocks.append([x, y, z, 0])
    blocks.append([5, 1, 5, 1])
    return {"palette": PALETTE, "blocks": blocks}


class FakeServer:
    name = "fake"

    def __init__(self):
        self.requests = []

    def ask(self, **req):
        self.requests.append(req)
        if req["op"] == "shot":
            Image.new("RGB", (8, 8)).save(req["out"])
        return {"ok": True}

    def close(self):
        pass


def test_strip_comments_keeps_code_and_strings():
    src = 'x = 1  # the throne of Zeus\n# a whole line\n\ns = "# not a comment"\nsafeSetBlock(x, 0, 0, "stone")\n'
    assert strip_comments(src) == 'x = 1\ns = "# not a comment"\nsafeSetBlock(x, 0, 0, "stone")'
    assert strip_comments("def broken(:\n  # x") == "def broken(:\n  # x"  # unparseable: left alone


def test_combine_is_the_weighted_mean_of_the_axes_that_apply():
    axes = {k: {"score": 6} for k, *_ in AXES}
    assert combine(axes) == 60.0
    axes["request"]["score"], axes["interior"]["score"] = 10, None
    assert combine(axes) == 70.0  # (10 + 6 + 6 + 6) / 4
    assert combine(axes, {"request": 3}) == 80.0  # (30 + 18) / 6
    del axes["look"]
    assert combine(axes) is None


def test_scene_tools(tmp_path):
    server = FakeServer()
    with Scene(room(), tmp_path, server=server) as scene:
        assert [p.name for _, p in scene.overview()] == [f"0{i}_overview_{v}.png" for i, v in
                                                         enumerate(("ne", "se", "sw", "nw", "top"), 1)]
        ne = server.requests[1]
        assert ne["position"][0] > ne["target"][0] and ne["position"][2] < ne["target"][2]  # east and north of it
        path, caption = scene.cutaway("above", 3)
        cut = json.loads(open(server.requests[-2]["path"]).read())
        assert max(b[1] for b in cut["blocks"]) == 3 and "y = 3" in caption and path.exists()
        with pytest.raises(LookError):
            scene.cutaway("above", 99)
        _, caption = scene.inside(5, 1, 4, "s")
        shot = server.requests[-1]
        assert shot["position"] == [5.5, 2.62, 4.5] and shot["target"][2] > shot["position"][2]  # south is +z
        _, caption = scene.inside(2, 1, 5, "e")  # in the wall: moved to the nearest free position
        assert "nearest free position" in caption
        assert "stone x" in scene.blocks_in(2, 1, 2, 8, 5, 8) and "lantern x1" in scene.blocks_in(5, 1, 5, 5, 1, 5)
        assert "all empty" in scene.blocks_in(4, 2, 4, 6, 4, 6)
        assert "x = 0..11" in scene.facts()


def test_soft_renderer_draws_the_build(tmp_path):
    assert box("oak_slab[type=top]") == (0, 0.5, 0, 1, 1, 1) and box("stone") == (0, 0, 0, 1, 1, 1)
    top, side = colours("grass_block")
    assert top[1] > top[0] and top[1] > top[2]  # the tinted top is green
    with Scene(room(), tmp_path, renderer="soft", size=96) as scene:
        path = scene.overview()[0][1]
        img = np.asarray(Image.open(path)).astype(int)
        assert img.shape == (96, 96, 3)
        centre, corner = img[48, 48], img[2, 2]
        assert abs(centre - corner).sum() > 60  # the room in the middle, sky in the corner
        inside, _ = scene.inside(5, 1, 6, "n")
        assert np.asarray(Image.open(inside)).std() > 1  # walls and a lantern, not one flat colour
        assert scene.renderer == "soft"


class FakeJudge:
    model = "fake"

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def turn(self, messages, force_submit=False):
        self.seen.append((len(messages), force_submit))
        calls = [{"id": f"c{len(self.seen)}_{i}", "name": n, "args": a} for i, (n, a) in enumerate(self.turns.pop(0))]
        return {"text": "", "reasoning": "", "calls": calls, "tokens_in": 100, "tokens_out": 10, "cost": 0.001,
                "message": {"role": "assistant", "content": ""}}


def test_grade_runs_the_looks_then_scores(tmp_path):
    scores = {k: {"score": 8, "evidence": "seen"} for k, *_ in AXES}
    judge = FakeJudge([[("cutaway", {"remove": "above", "position": 3}), ("blocks_in", dict(x1=0, y1=0, z1=0, x2=3, y2=3, z2=3))],
                       [("view", {"x": 5, "y": 2})],  # bad arguments: free, and reported
                       [("submit", {**scores, "summary": "a room"})]])
    trace = grade(judge, "a stone room", room(), "x = 1  # secret", tmp_path, looks=3, renderer="soft", size=64)
    assert trace["score"] == 80.0 and trace["looks"] == 2 and trace["turns"] == 3 and trace["error"] is None
    assert "secret" not in trace["steps"][0]["text"]
    assert [s["type"] for s in trace["steps"]] == ["given", "look", "look", "look", "submit"]
    assert "bad arguments" in trace["steps"][3]["result"]
    assert (tmp_path / "trace.html").exists() and json.loads((tmp_path / "trace.json").read_text())["score"] == 80.0


def test_grade_forces_a_submit_when_the_looks_are_used_up(tmp_path):
    look = [("cutaway", {"remove": "above", "position": 3})]
    partial = {k: {"score": 5, "evidence": ""} for k, *_ in AXES if k != "look"}
    judge = FakeJudge([look, [("cutaway", {"remove": "south", "position": 5})], [("submit", partial)], look, look, look, look])
    trace = grade(judge, "a stone room", room(), "", tmp_path, looks=2, renderer="soft", size=64)
    assert trace["score"] is None and trace["error"] == "the judge never submitted scores"
    assert judge.seen[2][1] is True  # after two looks the next turn may only submit


def test_viewer_saves_and_clears_labels(tmp_path):
    from judge.viewer import inside, save_label

    folder = tmp_path / "run" / "b1"
    folder.mkdir(parents=True)
    (folder / "trace.json").write_text(json.dumps({"prompt": "a room", "model": "m", "score": 70.0,
                                                    "axes": {"request": {"score": 7, "evidence": ""}}}))
    mine = {k: {"score": 6, "comment": "ok"} for k, *_ in AXES}
    mine["interior"] = {"na": True, "score": 2}
    mine["look"] = {"score": 40}
    label = save_label(tmp_path, folder, {"axes": mine, "notes": " missed the roof "})
    assert label["score"] == 70.0 and label["axes"]["look"]["score"] == 10.0  # (6 + 6 + 6 + 10) / 4, clamped
    assert label["axes"]["interior"] == {"score": None, "na": True, "comment": ""} and label["notes"] == "missed the roof"
    assert label["judge_score"] == 70.0 and label["dir"] == "run/b1"
    assert json.loads((tmp_path / "labels.jsonl").read_text())["score"] == 70.0
    assert save_label(tmp_path, folder, {"notes": "only a note"})["score"] is None  # not every axis filled
    assert save_label(tmp_path, folder, {}) is None and not (folder / "label.json").exists()
    assert (tmp_path / "labels.jsonl").read_text() == ""
    assert inside(tmp_path, "../x") is None and inside(tmp_path, "run/b1") == folder.resolve()
