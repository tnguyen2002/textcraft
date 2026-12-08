import json
from types import SimpleNamespace

import training.online_dpo as od


def test_prepare_splits_into_iterations(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(od, "ROOT", tmp_path)
    src = tmp_path / "prompts.jsonl"
    src.write_text("".join(json.dumps({"id": f"p{i}", "prompt": "x"}) + "\n" for i in range(25)))
    od.cmd_prepare(SimpleNamespace(name="t", source=str(src), chunk=10, limit=None, start="checkpoints/sft"))
    rs = od.iterations("t")
    assert [r.name for r in rs] == ["t_i01", "t_i02", "t_i03"]
    assert [sum(1 for _ in (r / "prompts.jsonl").open()) for r in rs] == [10, 10, 5]
    assert json.loads((tmp_path / "t" / "run.json").read_text())["start"] == "checkpoints/sft"
    od.cmd_status(SimpleNamespace(name="t"))
    assert "t_i03" in capsys.readouterr().out
