"""mc.server with a fake model backend: candidate selection, bed heads, failure reporting."""

from mc.server import Builder, add_bed_heads

GOOD = """Plan: a hut.
```python
fill(0, 0, 0, 6, 0, 6, "cobblestone")
walls(0, 1, 0, 6, 3, 6, "oak_planks")
fill(0, 4, 0, 6, 4, 6, "spruce_slab")
clear(3, 1, 0, 3, 2, 0)
place(3, 1, 0, "oak_door", facing="south")
place(2, 1, 2, "red_bed", facing="south")
```"""
BROKEN = "```python\nfill(0, 0, 0)\n```"


class Fake:
    name = "fake"

    def __init__(self, texts):
        self.texts, self.calls = texts, 0

    def generate(self, messages, n, temp, min_p, max_tokens):
        self.calls += 1
        assert "Build request: a hut" in messages[0]["content"] and "maximum edge 16" in messages[0]["content"]
        return {"texts": self.texts[:n], "gen_seconds": 1.0, "cost_usd": 0.001}


def test_picks_a_program_that_runs():
    out = Builder(Fake([BROKEN, "no code", GOOD]), n=3, tries=2, temp=1, min_p=0.05, max_tokens=10).build("a hut", "small")
    assert out["ok"] and out["info"]["candidates_tried"] == 3 and out["notes"] == "Plan: a hut."
    states = [out["palette"][i] for *_, i in out["blocks"]]
    assert "red_bed[facing=south,part=head]" in states and "oak_door[facing=south,half=upper]" in states


def test_reports_failure_after_tries():
    fake = Fake([BROKEN, BROKEN])
    out = Builder(fake, n=2, tries=2, temp=1, min_p=0.05, max_tokens=10).build("a hut", "small")
    assert not out["ok"] and fake.calls == 2 and out["errors"]


def test_bed_head_goes_toward_facing():
    b = add_bed_heads({"palette": ["red_bed[facing=east]"], "blocks": [[1, 0, 1, 0]]})
    assert [2, 0, 1, 1] in b["blocks"] and b["palette"][1] == "red_bed[facing=east,part=head]"


class FakeStream(Fake):
    def stream(self, messages, n, temp, min_p, max_tokens, accept=None):
        self.calls += 1
        text = self.texts[0]
        for k in range(0, len(text), 7):
            yield {"texts": [text[:k]], "tokens": [k], "stream_index": 0, "done": False}
        yield {"texts": self.texts[:n], "tokens": [len(t) for t in self.texts[:n]], "stream_index": 0, "done": True,
               "gen_seconds": 1.0, "cost_usd": 0.001}


def test_runnable_prefix():
    from mc.server import runnable_prefix
    assert runnable_prefix("notes only") == (None, False)
    code, done = runnable_prefix("Plan\n```python\nfill(0,0,0,1,0,1,'stone')\nfor i in range(3):\n    place(i,1,0,'stone')\npla")
    assert not done and code.strip() == "fill(0,0,0,1,0,1,'stone')"  # the loop may still grow
    code, done = runnable_prefix("```python\na = 1\nfor i in range(3):\n    place(i,1,0,'stone')\nb = 2\nc")
    assert code.endswith("place(i,1,0,'stone')\n") and not done
    assert runnable_prefix("```python\nx = 1\n```")[1]


def test_stream_sends_diffs_that_add_up_to_the_final_build():
    b = Builder(FakeStream([GOOD, BROKEN]), n=2, tries=1, temp=1, min_p=0.05, max_tokens=10)
    events = list(b.build_stream("a hut", "small", min_interval=0))
    assert events[0]["type"] == "start" and events[-1]["type"] == "final" and events[-1]["ok"]
    assert sum(e["type"] == "blocks" for e in events) >= 3  # blocks arrived while "generating"
    have = {}
    for e in events:
        for x, y, z in e.get("remove", []):
            have.pop((x, y, z))
        for x, y, z, st in e.get("set", []):
            have[(x, y, z)] = st
    full = Builder(Fake([GOOD]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10).build("a hut", "small")
    want = {(x, y, z): full["palette"][i] for x, y, z, i in full["blocks"]}
    assert have == want and events[-1]["info"]["blocks"] == len(want)


def test_stream_failure_takes_back_streamed_blocks():
    events = list(Builder(FakeStream([BROKEN]), n=1, tries=2, temp=1, min_p=0.05, max_tokens=10)
                  .build_stream("a hut", "small", min_interval=0))
    assert not events[-1]["ok"] and events[-1]["remove"] == []


def test_teacher_model_uses_its_own_backend_with_one_candidate():
    student, teacher = Fake([BROKEN]), Fake([GOOD, GOOD])
    b = Builder(student, n=3, tries=1, temp=1, min_p=0.05, max_tokens=10, models={"teacher": lambda: teacher})
    teacher.n, teacher.name = 1, "claude"
    out = b.build("a hut", "small", model="teacher")
    assert out["ok"] and out["info"]["backend"] == "claude" and out["info"]["candidates_tried"] == 1
    assert teacher.calls == 1 and student.calls == 0
    assert not b.build("a hut", "small")["ok"] and student.calls == 1  # the default is still the student


def test_teacher_stream_does_not_announce_a_gpu():
    teacher = FakeStream([GOOD])
    teacher.name = "claude"
    b = Builder(Fake([BROKEN]), n=3, tries=1, temp=1, min_p=0.05, max_tokens=10, models={"teacher": lambda: teacher})
    events = list(b.build_stream("a hut", "small", min_interval=0, model="teacher"))
    assert events[0]["backend"] == "claude" and events[-1]["ok"] and events[-1]["info"]["backend"] == "claude"
    assert all(e["type"] != "ready" for e in events)


MCBENCH = """```python
safeFill(0, 0, 0, 6, 0, 6, "cobblestone")
safeFill(0, 1, 0, 6, 3, 6, "oak_planks", {"mode": "hollow"})
safeFill(0, 4, 0, 6, 4, 6, "spruce_slab")
safeFill(3, 1, 0, 3, 2, 0, "air")
safeSetBlock(3, 1, 0, "oak_door", {"blockStates": {"facing": "south"}})
```"""


def test_mcbench_model_runs_programs_with_the_two_functions_only():
    def builder(texts):
        return Builder(Fake([BROKEN]), n=3, tries=1, temp=1, min_p=0.05, max_tokens=10,
                       models={"mcbench": lambda: FakeStream(texts), "teacher": lambda: Fake(texts)})
    out = builder([MCBENCH]).build("a hut", "small", model="mcbench")
    assert out["ok"] and out["info"]["model"] == "mcbench"
    assert "oak_door[facing=south,half=upper]" in out["palette"]
    assert not builder([GOOD]).build("a hut", "small", model="mcbench")["ok"]      # DSL functions do not exist there
    assert not builder([MCBENCH]).build("a hut", "small", model="teacher")["ok"]   # and the two are not in the DSL
    events = list(builder([MCBENCH]).build_stream("a hut", "small", min_interval=0, model="mcbench"))
    assert events[-1]["ok"] and events[-1]["info"]["blocks"] == out["info"]["blocks"]


def test_improve_builds_from_the_rewritten_prompt():
    class Sees(FakeStream):
        def generate(self, messages, n, temp, min_p, max_tokens):
            assert "Build request: a hut with a red bed" in messages[0]["content"]
            return super().generate([{"content": "Build request: a hut, maximum edge 16"}], n, temp, min_p, max_tokens)

        def stream(self, messages, n, temp, min_p, max_tokens, accept=None):
            assert "Build request: a hut with a red bed" in messages[0]["content"]
            yield from super().stream(messages, n, temp, min_p, max_tokens)

    def improver(prompt, size, max_edge):
        assert (prompt, size, max_edge) == ("a hut", "small", 16)
        return "a hut with a red bed", 0.01

    b = Builder(Sees([GOOD]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10, improver=improver)
    out = b.build("a hut", "small", improve=True)
    assert out["ok"] and out["improved_prompt"] == "a hut with a red bed" and out["info"]["cost_usd"] == 0.011
    events = list(b.build_stream("a hut", "small", min_interval=0, improve=True))
    assert events[1] == {"type": "prompt", "prompt": "a hut with a red bed"} and events[-1]["ok"]
    plain = Builder(Fake([GOOD]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10, improver=improver)
    assert "improved_prompt" not in plain.build("a hut", "small")
