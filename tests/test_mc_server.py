"""mc.server with a fake model backend: candidate selection, bed heads, failure reporting."""

from mc.server import Builder, add_bed_heads

GOOD = """Plan: a hut.
```python
safeFill(0, 0, 0, 6, 0, 6, "cobblestone")
safeFill(0, 1, 0, 6, 3, 6, "oak_planks", {"mode": "hollow"})
safeFill(0, 4, 0, 6, 4, 6, "spruce_slab")
safeFill(3, 1, 0, 3, 2, 0, "air")
safeSetBlock(3, 1, 0, "oak_door", {"blockStates": {"facing": "south"}})
safeSetBlock(2, 2, 2, "red_bed", {"blockStates": {"facing": "south"}})
```"""
BROKEN = "```python\nsafeFill(0, 0, 0)\n```"


class Fake:
    name = "fake"

    def __init__(self, texts):
        self.texts, self.calls = texts, 0

    def generate(self, messages, n, temp, min_p, max_tokens):
        self.calls += 1
        assert "Build request: a hut" in messages[0]["content"] and "maximum edge 64" in messages[0]["content"]
        assert len(messages) == 1  # the backend adds the system prompt (mc.server.with_system / ClaudeBackend)
        return {"texts": self.texts[:n], "gen_seconds": 1.0, "cost_usd": 0.001}


def test_picks_a_program_that_runs():
    out = Builder(Fake([BROKEN, "no code", GOOD]), n=3, tries=2, temp=1, min_p=0.05, max_tokens=10).build("a hut", "large")
    assert out["ok"] and out["info"]["candidates_tried"] == 3 and out["notes"] == "Plan: a hut."
    states = [out["palette"][i] for *_, i in out["blocks"]]
    assert "red_bed[facing=south,part=head]" in states and "oak_door[facing=south,half=upper]" in states


def test_reports_failure_after_tries():
    fake = Fake([BROKEN, BROKEN])
    out = Builder(fake, n=2, tries=2, temp=1, min_p=0.05, max_tokens=10).build("a hut", "large")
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
    code, done = runnable_prefix("Plan\n```python\nsafeFill(0,0,0,1,0,1,'stone')\nfor i in range(3):\n    safeSetBlock(i,1,0,'stone')\npla")
    assert not done and code.strip() == "safeFill(0,0,0,1,0,1,'stone')"  # the loop may still grow
    code, done = runnable_prefix("```python\na = 1\nfor i in range(3):\n    safeSetBlock(i,1,0,'stone')\nb = 2\nc")
    assert code.endswith("safeSetBlock(i,1,0,'stone')\n") and not done
    assert runnable_prefix("```python\nx = 1\n```")[1]


def test_stream_sends_diffs_that_add_up_to_the_final_build():
    b = Builder(FakeStream([GOOD, BROKEN]), n=2, tries=1, temp=1, min_p=0.05, max_tokens=10)
    events = list(b.build_stream("a hut", "large", min_interval=0))
    assert events[0]["type"] == "start" and events[-1]["type"] == "final" and events[-1]["ok"]
    assert sum(e["type"] == "blocks" for e in events) >= 3  # blocks arrived while "generating"
    have = {}
    for e in events:
        for x, y, z in e.get("remove", []):
            have.pop((x, y, z))
        for x, y, z, st in e.get("set", []):
            have[(x, y, z)] = st
    full = Builder(Fake([GOOD]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10).build("a hut", "large")
    want = {(x, y, z): full["palette"][i] for x, y, z, i in full["blocks"]}
    assert have == want and events[-1]["info"]["blocks"] == len(want)


def test_stream_failure_takes_back_streamed_blocks():
    events = list(Builder(FakeStream([BROKEN]), n=1, tries=2, temp=1, min_p=0.05, max_tokens=10)
                  .build_stream("a hut", "large", min_interval=0))
    assert not events[-1]["ok"] and events[-1]["remove"] == []


def test_teacher_model_uses_its_own_backend_with_one_candidate():
    student, teacher = Fake([BROKEN]), Fake([GOOD, GOOD])
    b = Builder(student, n=3, tries=1, temp=1, min_p=0.05, max_tokens=10, models={"teacher": lambda: teacher})
    teacher.n, teacher.name = 1, "claude"
    out = b.build("a hut", "large", model="teacher")
    assert out["ok"] and out["info"]["backend"] == "claude" and out["info"]["candidates_tried"] == 1
    assert teacher.calls == 1 and student.calls == 0
    assert not b.build("a hut", "large")["ok"] and student.calls == 1  # the default is still the student


def test_teacher_stream_does_not_announce_a_gpu():
    teacher = FakeStream([GOOD])
    teacher.name = "claude"
    b = Builder(Fake([BROKEN]), n=3, tries=1, temp=1, min_p=0.05, max_tokens=10, models={"teacher": lambda: teacher})
    events = list(b.build_stream("a hut", "large", min_interval=0, model="teacher"))
    assert events[0]["backend"] == "claude" and events[-1]["ok"] and events[-1]["info"]["backend"] == "claude"
    assert all(e["type"] != "ready" for e in events)


def test_improve_builds_from_the_rewritten_prompt():
    class Sees(FakeStream):
        def generate(self, messages, n, temp, min_p, max_tokens):
            assert "Build request: a hut with a red bed" in messages[0]["content"]
            return super().generate([{"content": "Build request: a hut, maximum edge 64"}], n, temp, min_p, max_tokens)

        def stream(self, messages, n, temp, min_p, max_tokens, accept=None):
            assert "Build request: a hut with a red bed" in messages[0]["content"]
            yield from super().stream(messages, n, temp, min_p, max_tokens)

    def improver(prompt, size, max_edge):
        assert (prompt, size, max_edge) == ("a hut", "large", 64)
        return "a hut with a red bed", 0.01

    b = Builder(Sees([GOOD]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10, improver=improver)
    out = b.build("a hut", "large", improve=True)
    assert out["ok"] and out["improved_prompt"] == "a hut with a red bed" and out["info"]["cost_usd"] == 0.011
    events = list(b.build_stream("a hut", "large", min_interval=0, improve=True))
    assert events[1] == {"type": "prompt", "prompt": "a hut with a red bed"} and events[-1]["ok"]
    plain = Builder(Fake([GOOD]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10, improver=improver)
    assert "improved_prompt" not in plain.build("a hut", "large")


def test_xlarge_runs_on_a_128_grid_and_says_so():
    far = "```python\nsafeFill(20, 0, 20, 110, 0, 110, 'stone')\nsafeFill(60, 1, 60, 70, 100, 70, 'oak_planks')\n```"

    class Sees(FakeStream):
        def stream(self, messages, n, temp, min_p, max_tokens, accept=None):
            text = messages[0]["content"]
            assert "maximum edge 128" in text and "SIZE = 128" in text and "x = 64, z = 64" in text
            yield from super().stream(messages, n, temp, min_p, max_tokens)

    events = list(Builder(Sees([far]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10)
                  .build_stream("a tower", "xlarge", min_interval=0))
    assert events[0]["grid"] == 128 and events[0]["max_edge"] == 128
    assert events[-1]["ok"] and events[-1]["info"]["bbox"] == [91, 101, 91]
    large = list(Builder(FakeStream([far]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10)
                 .build_stream("a tower", "large", min_interval=0))
    assert large[0]["grid"] == 64 and large[-1]["info"]["bbox"] == [44, 64, 44]   # clipped by the 64 grid


BETTER = GOOD.replace('"spruce_slab")', '"spruce_slab")\nsafeFill(2, 5, 2, 4, 5, 4, "spruce_slab")\nsafeSetBlock(9, 9, 9, "not_a_block")')


class Scripted:
    """A fake Claude for the agent loop: replies in order and records the conversations it was given."""
    name, n = "claude", 1

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def stream(self, messages, n, temp, min_p, max_tokens, accept=None):
        self.seen.append([dict(m) for m in messages])
        text = self.replies[len(self.seen) - 1]
        for k in range(0, len(text), 9):
            yield {"texts": [text[:k]], "tokens": [k], "stream_index": 0, "done": False}
        yield {"texts": [text], "tokens": [len(text)], "stream_index": 0, "done": True, "gen_seconds": 1.0,
               "cost_usd": 0.01, "content": [{"type": "text", "text": text}]}


def agent(replies, rounds=2):
    fake, renders = Scripted(replies), []

    def renderer(build, keep):
        renders.append((len(build["blocks"]), keep.name))
        return b"png"

    b = Builder(Fake([BROKEN]), n=3, tries=1, temp=1, min_p=0.05, max_tokens=10, models={"agent": lambda: fake},
                agent_rounds=rounds, renderer=renderer)
    return b, fake, renders


def replay(events):
    have = {}
    for e in events:
        for x, y, z in e.get("remove", []):
            have.pop((x, y, z))
        for x, y, z, st in e.get("set", []):
            have[(x, y, z)] = st
    return have


def test_agent_reviews_renders_and_keeps_the_revision():
    b, fake, renders = agent([GOOD, BETTER, "DONE"])
    events = list(b.build_stream("a hut", "large", min_interval=0, model="agent"))
    final = events[-1]
    assert final["ok"] and final["info"]["model"] == "agent" and final["info"]["rounds"] == 3
    assert final["info"]["blocks"] == len(replay(events)) and "safeFill(2, 5, 2" in final["program"]
    assert final["warnings"][0].startswith("line 5: unknown block 'not_a_block'") and final["info"]["warnings"] == 1
    assert [e["text"][:11] for e in events if e["type"] == "note"] == ["Review 1 of", "Review 2 of", "The model i"]
    assert len(renders) == 2 and renders[0][0] < renders[1][0]                    # it saw the first build, then the revision
    review = fake.seen[1][-1]["content"]                                          # the user turn after the first program
    assert review[0]["type"] == "image" and "four corner views" in review[1]["text"]
    assert "not_a_block" in fake.seen[2][-1]["content"][1]["text"]                # skipped calls are reported back
    assert [m["role"] for m in fake.seen[2]] == ["user", "assistant", "user", "assistant", "user"]
    assert [r["ok"] for r in final["rounds"]] == [True, True, False] and final["rounds"][2]["done"]
    plain = agent([GOOD, BETTER, "DONE"])[0].build("a hut", "large", model="agent")
    assert plain["ok"] and len(plain["blocks"]) == final["info"]["blocks"] and "_build" not in plain


def test_agent_gets_errors_back_and_keeps_the_last_build_that_ran():
    b, fake, renders = agent([BROKEN, GOOD, BROKEN], rounds=2)
    events = list(b.build_stream("a hut", "large", min_interval=0, model="agent"))
    assert events[-1]["ok"] and "red_bed" in events[-1]["program"] and len(renders) == 1   # only the build that ran, and not on the last round
    assert "The program failed: TypeError" in fake.seen[1][-1]["content"]
    assert [r["ok"] for r in events[-1]["rounds"]] == [False, True, False]
    failed = list(agent([BROKEN, "no code", BROKEN])[0].build_stream("a hut", "large", min_interval=0, model="agent"))
    assert not failed[-1]["ok"] and failed[-1]["remove"] == []


def test_a_program_that_places_nothing_is_a_failure():
    nothing = "```python\nsafeSetBlock(0, 0, 0, 'not_a_block')\n```"
    out = Builder(Fake([nothing]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10).build("a hut", "large")
    assert not out["ok"] and "placed no blocks" in out["errors"][0] and "not_a_block" in out["errors"][0]


CHIMNEY = "A chimney.\n```python\nsafeFill(5, 5, 5, 5, 7, 5, 'bricks')\nsafeSetBlock(9, 9, 9, 'not_a_block')\n```"
NO_BED = "```python\nsafeFill(2, 2, 2, 2, 2, 3, 'air')\n```"


class Refiner(FakeStream):
    """Records the user turn of each request."""

    def __init__(self, texts):
        super().__init__(texts)
        self.seen = []

    def generate(self, messages, n, temp, min_p, max_tokens):
        self.seen.append(messages[0]["content"])
        return super().generate(messages, n, temp, min_p, max_tokens)

    def stream(self, messages, n, temp, min_p, max_tokens, accept=None):
        self.seen.append(messages[0]["content"])
        yield from super().stream(messages, n, temp, min_p, max_tokens)


def builder_of(fake, **kw):
    return Builder(fake, n=1, tries=1, temp=1, min_p=0.05, max_tokens=10, **kw)


def test_refine_runs_new_code_on_top_of_the_earlier_program():
    first = builder_of(Fake([GOOD])).build("a hut", "large")
    fake = Refiner([CHIMNEY])
    out = builder_of(fake).build("add a chimney", "large", refine={"program": first["program"], "prompt": "a hut"})
    said = fake.seen[0]
    assert "Build request: a hut" in said and first["program"] in said and "change to it: add a chimney" in said
    assert out["ok"] and out["program"].startswith(first["program"]) and out["info"]["refined"]
    assert "# Refinement: add a chimney\nsafeFill(5, 5, 5" in out["program"]
    want = {(x, y, z): first["palette"][i] for x, y, z, i in first["blocks"]}
    want.update({(5, y, 5): "bricks" for y in (5, 6, 7)})
    assert {(x, y, z): out["palette"][i] for x, y, z, i in out["blocks"]} == want
    assert out["info"]["warnings"] == 1 and "not_a_block" in out["warnings"][0]


def test_refine_again_builds_on_the_refined_program_and_can_remove_blocks():
    b = builder_of(Fake([GOOD]))
    first = b.build("a hut", "large")
    second = builder_of(Refiner([CHIMNEY])).build("add a chimney", "large",
                                                  refine={"program": first["program"], "prompt": "a hut"})
    fake = Refiner([NO_BED])
    third = builder_of(fake).build("no bed", "large", refine={"program": second["program"], "prompt": "a hut"})
    assert "# Refinement: add a chimney" in fake.seen[0]            # the model sees the earlier refinement's code
    states = {third["palette"][i] for *_, i in third["blocks"]}
    assert third["ok"] and "bricks" in states and not any("red_bed" in s for s in states)
    assert third["info"]["warnings"] == 0 and third["warnings"] == []  # the chimney's skipped call is not new
    assert third["program"].count("# Refinement:") == 2


def test_refine_stream_sends_only_the_change():
    first = builder_of(Fake([GOOD])).build("a hut", "large")
    have = {(x, y, z): first["palette"][i] for x, y, z, i in first["blocks"]}
    refine = {"program": first["program"], "prompt": "a hut"}
    events = list(builder_of(Refiner([NO_BED])).build_stream("no bed", "large", min_interval=0, refine=refine))
    assert events[-1]["ok"] and sum(len(e.get("set", [])) for e in events) == 0
    assert sorted(p for e in events for p in e.get("remove", [])) == [[2, 2, 2], [2, 2, 3]]   # the bed and its head
    events = list(builder_of(Refiner([CHIMNEY])).build_stream("add a chimney", "large", min_interval=0, refine=refine))
    for e in events:
        for x, y, z, st in e.get("set", []):
            have[(x, y, z)] = st
    full = builder_of(Fake([GOOD.rstrip("`") + "safeFill(5, 5, 5, 5, 7, 5, 'bricks')\n```"]))
    want = full.build("a hut", "large")
    assert have == {(x, y, z): want["palette"][i] for x, y, z, i in want["blocks"]}
    assert sum(len(e.get("set", [])) for e in events) == 3


def test_refine_that_fails_or_changes_nothing_leaves_the_build():
    first = builder_of(Fake([GOOD])).build("a hut", "large")
    refine = {"program": first["program"], "prompt": "a hut"}
    same = "```python\nsafeFill(0, 0, 0, 6, 0, 6, 'cobblestone')\n```"
    out = builder_of(Fake([same])).build("a floor", "large", refine=refine)
    assert not out["ok"] and "NoChange" in out["errors"][0]
    half = "```python\nsafeFill(5, 5, 5, 5, 7, 5, 'bricks')\npad = 1\nsafeFill(0, 0, 0)\n```"    # streams a chimney, then fails
    events = list(builder_of(FakeStream([half])).build_stream("add a chimney", "large", min_interval=0, refine=refine))
    assert not events[-1]["ok"] and any(e.get("set") for e in events[:-1])
    assert events[-1]["set"] == [] and sorted(events[-1]["remove"]) == [[5, 5, 5], [5, 6, 5], [5, 7, 5]]
    try:
        builder_of(Fake([CHIMNEY])).build("x", "large", refine={"program": "safeFill(0, 0, 0)", "prompt": "a hut"})
        assert False
    except RuntimeError as e:
        assert "does not run" in str(e)


def test_refine_of_an_agent_build_is_one_teacher_pass():
    first = builder_of(Fake([GOOD])).build("a hut", "large")
    teacher = Refiner([CHIMNEY])
    teacher.name, teacher.n = "claude", 1
    b = builder_of(Fake([BROKEN]), models={"teacher": lambda: teacher})
    out = b.build("add a chimney", "large", model="agent", improve=True,
                  refine={"program": first["program"], "prompt": "a hut"})
    assert out["ok"] and out["info"]["model"] == "teacher" and "improved_prompt" not in out


EDIT = """The roof is flat and bare.
<<<<<<< SEARCH
safeFill(0, 4, 0, 6, 4, 6, "spruce_slab")
=======
safeFill(0, 4, 0, 6, 4, 6, "spruce_planks")
safeFill(1, 5, 1, 5, 5, 5, "spruce_slab")
>>>>>>> REPLACE

<<<<<<< SEARCH
=======
safeSetBlock(3, 6, 3, "lantern")
>>>>>>> REPLACE
"""
MISS = "<<<<<<< SEARCH\nsafeFill(9, 9, 9)\n=======\npass\n>>>>>>> REPLACE"


def test_agent_revises_with_edits_not_a_rewrite():
    from mc.server import AGENT_SYSTEM, apply_edits, parse_edits
    assert "<<<<<<< SEARCH" in AGENT_SYSTEM and "What good builds have" in AGENT_SYSTEM
    b, fake, renders = agent([GOOD, EDIT, "DONE"])
    events = list(b.build_stream("a hut", "large", min_interval=0, model="agent"))
    final, prog = events[-1], events[-1]["program"]
    assert final["ok"] and final["rounds"][1]["edits"] == 2 and final["rounds"][1]["ok"]
    assert '"spruce_planks")\nsafeFill(1, 5, 1, 5, 5, 5' in prog and prog.rstrip().endswith('"lantern")')
    assert 'safeFill(0, 0, 0, 6, 0, 6, "cobblestone")' in prog and "red_bed" in prog      # untouched lines stay
    assert final["info"]["blocks"] == len(replay(events)) and "edit blocks" in fake.seen[1][-1]["content"][1]["text"]
    two = "a = 1\nb = 1\na = 1\n"
    assert apply_edits(two, [("a = 1", "a = 2")])[0] is None and "2 places" in apply_edits(two, [("a = 1", "a = 2")])[1]
    assert apply_edits(two, [("b = 1\na = 1", "c = 3")])[0] == "a = 1\nc = 3\n"
    assert apply_edits("if x:\n    y = 1   \n", parse_edits("<<<<<<< SEARCH\n    y = 1\n=======\n>>>>>>> REPLACE"))[0] == "if x:\n"


def test_agent_edit_that_does_not_apply_or_breaks_the_program_is_sent_back():
    b, fake, renders = agent([GOOD, MISS, EDIT], rounds=2)
    events = list(b.build_stream("a hut", "large", min_interval=0, model="agent"))
    assert events[-1]["ok"] and "lantern" in events[-1]["program"] and len(renders) == 1
    assert "Edit 1 could not be applied" in fake.seen[2][-1]["content"]
    assert events[-1]["rounds"][1]["error"]["type"] == "EditError"
    fix = "<<<<<<< SEARCH\nsafeFill(0, 0, 0)\n=======\nsafeFill(0, 0, 0, 3, 0, 3, 'stone')\nsafeFill(0, 1, 0, 3, 3, 3, 'oak_planks')\nsafeFill(0, 4, 0, 3, 4, 3, 'oak_slab')\n>>>>>>> REPLACE"
    b, fake, _ = agent([BROKEN, fix], rounds=1)                                    # a failed first program is fixed by an edit
    out = list(b.build_stream("a hut", "large", min_interval=0, model="agent"))[-1]
    assert out["ok"] and out["program"].startswith("safeFill(0, 0, 0, 3, 0, 3") and "Fix it. Reply with edit blocks" in fake.seen[1][-1]["content"]


def test_a_malformed_edit_block_is_rejected_not_pasted_into_the_program():
    from mc.server import apply_edits, parse_edits
    bad = "<<<<<<< SEARCH\na = 1\n=======\na = 2\n=======\nb = 1\n>>>>>>> REPLACE"
    out, why = apply_edits("a = 1\nb = 1\n", parse_edits(bad))
    assert out is None and "malformed" in why


def test_batch_endpoint_returns_every_build_in_order(tmp_path, monkeypatch):
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    import mc.server as S

    monkeypatch.setattr(S, "BUILD_LOG", tmp_path / "builds.jsonl")
    builder = Builder(Fake([GOOD]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10)
    server = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(builder))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(body):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/build/batch",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        code, out = post({"size": "large", "requests": ["a hut", {"prompt": "a hut", "samples": 2}]})
        assert code == 200 and out["info"] == {**out["info"], "builds": 3, "ran": 3}
        assert [(r["index"], r["sample"]) for r in out["results"]] == [(0, 0), (1, 0), (1, 1)]
        assert all(r["ok"] and r["blocks"] and r["info"]["size"] == "large" for r in out["results"])
        assert len((tmp_path / "builds.jsonl").read_text().splitlines()) == 3
        assert post({"requests": []})[0] == 400
        assert post({"requests": [{"prompt": "a hut", "model": "nope"}]})[0] == 400
        assert post({"requests": ["a hut"], "samples": S.MAX_BATCH + 1})[0] == 400
    finally:
        server.shutdown()


ANIMATED = """Sails turn.
```python
safeFill(0, 0, 0, 4, 4, 4, "stone_bricks")
for i in range(3):
    frame(ticks=5)
    safeSetBlock(i, 5, 2, "white_wool")
```"""


class FakeAnimate(FakeStream):
    def generate(self, messages, n, temp, min_p, max_tokens):
        self.seen = messages[0]["content"]
        return {"texts": self.texts[:n], "gen_seconds": 1.0, "cost_usd": 0.001}

    def stream(self, messages, n, temp, min_p, max_tokens, accept=None):
        self.seen = messages[0]["content"]
        yield from super().stream(messages, n, temp, min_p, max_tokens, accept)


def test_animate_sends_the_animation_reference_and_returns_frames():
    fake = FakeAnimate([ANIMATED])
    out = Builder(fake, n=1, tries=1, temp=1, min_p=0.05, max_tokens=10).build("a mill", "large", animate=True)
    assert "frame(ticks=10)" in fake.seen and "Make this build animated" in fake.seen
    assert out["ok"] and out["info"]["frames"] == 3 and out["info"]["animated_blocks"] == 3
    anim = out["animation"]
    assert anim["ticks"] == [5, 5, 5] and len(anim["frames"]) == 3
    assert [0, 5, 2, "white_wool"] in anim["frames"][0] and [0, 5, 2, "air"] in anim["frames"][1]
    states = {(x, y, z): out["palette"][i] for x, y, z, i in out["blocks"]}
    assert states[(0, 5, 2)] == "white_wool" and (1, 5, 2) not in states  # the still build is frame 0


def test_animate_stream_final_carries_frames_and_plain_builds_do_not():
    fake = FakeAnimate([ANIMATED])
    events = list(Builder(fake, n=1, tries=1, temp=1, min_p=0.05, max_tokens=10)
                  .build_stream("a mill", "large", animate=True))
    assert events[-1]["type"] == "final" and len(events[-1]["animation"]["frames"]) == 3
    plain = FakeAnimate([GOOD])
    out = Builder(plain, n=1, tries=1, temp=1, min_p=0.05, max_tokens=10).build("a hut", "large")
    assert "animation" not in out and "frame(" not in plain.seen


PEOPLED = """A guard.
```python
safeFill(0, 0, 0, 4, 0, 4, "stone_bricks")
summon(2, 1, 2, "armor_stand", {"facing": "north", "armor": {"head": "iron_helmet"}, "pose": {"right_arm": [-90, 0, 0]}})
summon(1, 1, 1, "dragon")
```"""


def test_teacher_gets_the_entity_reference_and_the_reply_carries_entities():
    teacher, student = FakeAnimate([PEOPLED]), FakeAnimate([PEOPLED])
    b = Builder(student, n=1, tries=1, temp=1, min_p=0.05, max_tokens=10, models={"teacher": lambda: teacher})
    out = b.build("a gate", "small", model="teacher")
    assert "summon(x, y, z, entityType" in teacher.seen
    assert out["ok"] and out["info"]["entities"] == 1 and out["info"]["warnings"] == 1  # the dragon is skipped
    (e,) = out["entities"]
    assert e["type"] == "armor_stand" and e["pos"] == [2.0, 1.0, 2.0] and e["yaw"] == 180.0
    assert "iron_helmet" in e["nbt"] and "RightArm:[-90f,0f,0f]" in e["nbt"]
    final = list(b.build_stream("a gate", "small", model="teacher"))[-1]
    assert final["type"] == "final" and len(final["entities"]) == 1
    b.build("a gate", "small")
    assert "summon(" not in student.seen  # the students are not told about it


def test_a_teacher_rewrite_may_add_people_and_a_student_rewrite_may_not():
    seen = []

    def improver(prompt, size, max_edge, entities=False):
        seen.append(entities)
        return prompt + " with a guard", 0.0

    teacher = FakeAnimate([PEOPLED])
    b = Builder(FakeAnimate([PEOPLED]), n=1, tries=1, temp=1, min_p=0.05, max_tokens=10, improver=improver,
                models={"teacher": lambda: teacher})
    b.build("a gate", "small", model="teacher", improve=True)
    b.build("a gate", "small", improve=True)
    assert seen == [True, False] and "with a guard" in teacher.seen


def test_a_student_told_about_summon_gets_people_in_its_rewrite_but_not_the_entity_reference():
    seen = []

    def improver(prompt, size, max_edge, entities=False):
        seen.append(entities)
        return prompt + " with a guard", 0.0

    student = FakeAnimate([PEOPLED])
    student.summon = True  # as the default ModalBackend(..., summon=True)
    b = Builder(student, n=1, tries=1, temp=1, min_p=0.05, max_tokens=10, improver=improver)
    out = b.build("a gate", "small", improve=True)
    assert seen == [True] and "with a guard" in student.seen
    assert "summon(x, y, z, entityType" not in student.seen  # the long reference stays out of its request
    assert out["ok"] and len(out["entities"]) == 1


def test_the_student_system_message_mentions_summon():
    from mc.server import STUDENT_SYSTEM
    assert "summon(x, y, z, entityType, options)" in STUDENT_SYSTEM
