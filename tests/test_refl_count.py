"""GD6: eval/refl_count.py counts lessons that actually reached a fix prompt."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import refl_count as RC  # noqa: E402


def test_count_run(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    for tid, n, ok in (("G1_01", 0, True), ("G1_02", 1, True), ("G4_04", 3, False), ("G3_02", 2, True)):
        (res / f"{tid}.json").write_text(json.dumps({"task_id": tid, "passed": ok, "lessons": ["x"] * n}),
                                         encoding="utf-8")
    c = RC.count_run(tmp_path)
    assert c["lessons_total"] == 6
    assert c["prompts_with_lessons"] == 3                      # 1 lesson alone never reaches a prompt
    assert sorted(c["tasks"]) == ["G3_02", "G4_04"] and c["tasks"]["G4_04"]["prompts_with_lessons"] == 2
    assert c["passed_where_injected"] == 1
