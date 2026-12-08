import json
from types import SimpleNamespace

import training.online_dpo as od


def test_prepare_splits_into_rounds(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(od, "ROOT", tmp_path)
    src = tmp_path / "prompts.jsonl"
    src.write_text("".join(json.dumps({"id": f"p{i}", "prompt": "x"}) + "\n" for i in range(25)))
    od.cmd_prepare(SimpleNamespace(name="t", source=str(src), chunk=10, limit=None, start="checkpoints/sft"))
    rs = od.rounds("t")
    assert [r.name for r in rs] == ["t_r01", "t_r02", "t_r03"]
    assert [sum(1 for _ in (r / "prompts.jsonl").open()) for r in rs] == [10, 10, 5]
    assert json.loads((tmp_path / "t" / "run.json").read_text())["start"] == "checkpoints/sft"
    od.cmd_status(SimpleNamespace(name="t"))
    assert "t_r03" in capsys.readouterr().out
