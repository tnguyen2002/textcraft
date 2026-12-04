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
