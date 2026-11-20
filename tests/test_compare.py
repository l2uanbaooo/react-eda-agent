"""GD6: eval/compare.py groups runs by config (seed ignored) and computes
mean/sd over seeds plus a paired per-task comparison."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import compare as CMP  # noqa: E402


def _res(tid, passed, incidents=()):
    return {"task_id": tid, "group": tid[:2], "passed": passed, "infra_error": False, "status": "final",
            "answer_source": "answer", "check": {"reason": ""}, "error_codes": {},
            "incidents": list(incidents), "n_exec_errors": len(incidents), "n_exec": 2, "steps": 3,
            "n_repeated_code": 0, "duration_s": 1.0, "llm_tokens": {"prompt": 1, "completion": 1},
            "sandbox": "docker", "model": "m", "experiment_hash": "h", "successful_code": []}


def _write_run(runs, run_id, seed, profiling, passes):
    d = runs / run_id
    (d / "results").mkdir(parents=True)
    exp = {"seed": seed, "profiling": profiling, "reflexion": True, "model": "m"}
    (d / "manifest.json").write_text(json.dumps({"experiment": exp}), encoding="utf-8")
    for tid, ok in passes.items():
        (d / "results" / f"{tid}.json").write_text(json.dumps(_res(tid, ok)), encoding="utf-8")


def test_groups_by_config_ignoring_seed(tmp_path):
    base = {"G1_01": True, "G1_02": False, "G2_01": True, "G2_02": False}
    _write_run(tmp_path, "base-s42", 42, False, base)
    _write_run(tmp_path, "base-s43", 43, False, {**base, "G1_02": True})
    _write_run(tmp_path, "base-s44", 44, False, base)
    _write_run(tmp_path, "prof-s42", 42, True, {**base, "G1_02": True, "G2_01": False})
    _write_run(tmp_path, "prof-s43", 43, True, {**base, "G1_02": True})
    runs = [CMP._load_run(tmp_path, r) for r in ("base-s42", "base-s43", "base-s44", "prof-s42", "prof-s43")]
    c = CMP.compare(runs)
    ref, prof = c["groups"]
    assert ref["label"] == "reference" and ref["seeds"] == [42, 43, 44]
    assert prof["label"] == "profiling=True" and prof["seeds"] == [42, 43]
    assert ref["K1_mean"] == pytest.approx((0.5 + 0.75 + 0.5) / 3, abs=1e-4)
    assert ref["K1_sd"] == pytest.approx(0.1443, abs=1e-3) and ref["K1_min"] == 0.5
    assert ref["pass_count"] == {"G1_01": 3, "G1_02": 1, "G2_01": 3, "G2_02": 0}
    assert prof["pass_count"]["G1_02"] == 2 and prof["seen"]["G1_02"] == 2
    p = prof["paired_vs_reference"]
    assert p["tasks_better"] == ["G1_02"] and p["tasks_worse"] == ["G1_01", "G2_01"]
    md = CMP.to_markdown("t", c)
    assert "| G1_02 | 1/3 | 2/2 |" in md and "profiling=True" in md
    # stability across seeds inside a group
    assert ref["unstable_tasks"] == ["G1_02"] and ref["always_pass"] == 2 and ref["always_fail"] == 1
    assert prof["unstable_tasks"] == ["G2_01"]
    assert "| reference | 2 | 1 | 1: G1_02 |" in md


def test_single_run_has_no_sd(tmp_path):
    _write_run(tmp_path, "a", 42, True, {"G1_01": True})
    c = CMP.compare([CMP._load_run(tmp_path, "a")])
    assert c["groups"][0]["K1_sd"] is None
    assert "± " not in CMP.to_markdown("t", c).split("\n")[6]


def test_missing_run_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        CMP._load_run(tmp_path, "nope")
