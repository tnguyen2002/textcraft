import asyncio
from types import SimpleNamespace

from programs import generate
from prompts.taxonomy import MIX_V2, SIZES_V2, sample_specs_v2

REC = {"id": "abc123", "prompt": "a small oak hut", "size": "small", "max_edge": 16, "category": "house"}


def test_batch_request_shape():
    args = SimpleNamespace(model="claude-opus-5-5", effort="low")
    req = generate.batch_request(REC, args)
    assert req["custom_id"] == "abc123"
    params = req["params"]
    assert params["output_config"] == {"effort": "low"}
    assert params["system"][0]["cache_control"]["type"] == "ephemeral"
    assert "fallbacks" not in params and "stream" not in params  # batch requests may not set either
    assert "a small oak hut" in params["messages"][0]["content"]


def test_execute_reply_runs_program_and_reports_failures():
    ok = asyncio.run(generate.execute_reply(
        REC, 'plan\n```python\nsafeFill(30, 0, 30, 34, 3, 34, "oak_planks")\n```', "end_turn", {}, "m"))
    assert ok["ok"] and ok["build"]["blocks"] and len(ok["attempts"]) == 1
    empty = asyncio.run(generate.execute_reply(REC, "```python\nx = 1\n```", "end_turn", {}, "m"))
    assert not empty["ok"] and empty["attempts"][0]["error"]["type"] == "Empty"
    nocode = asyncio.run(generate.execute_reply(REC, "no code here", "end_turn", {}, "m"))
    assert nocode["attempts"][0]["error"]["type"] == "NoCode"
    refused = asyncio.run(generate.execute_reply(REC, "", "refusal", {}, "m"))
    assert not refused["ok"] and refused["attempts"][0]["error"]["type"] == "refusal"


def test_batch_cost_is_half_price():
    u = SimpleNamespace(input_tokens=1_000_000, output_tokens=1_000_000, cache_creation_input_tokens=0,
                        cache_read_input_tokens=0)
    assert generate.batch_cost(u) == 12.0


def test_mix_v2_counts():
    import random

    by_size = {s: sum(sizes.get(s, 0) for sizes in MIX_V2.values()) for s in SIZES_V2}
    assert by_size == {"small": 1000, "medium": 2000, "large": 4500, "xlarge": 2500}
    specs = sample_specs_v2(random.Random(0))
    assert len(specs) == 7500 and all(s.max_edge == SIZES_V2[s.size] for s in specs)
