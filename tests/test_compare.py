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


TASKS8 = [f"G{g}_0{i}" for g in (1, 2) for i in range(1, 5)]


def _decide(tmp_path, ref_passes, fix_passes, targets, targeted=False):
    """ref_passes/fix_passes: {task: passes over 3 seeds}; builds 3+3 runs."""
    for s in (42, 43, 44):
        k = s - 42
        _write_run(tmp_path, f"ref-s{s}", s, False, {t: k < ref_passes.get(t, 3) for t in TASKS8})
        _write_run(tmp_path, f"fix-s{s}", s, True, {t: k < fix_passes.get(t, 3) for t in TASKS8})
    tf = tmp_path / "targets.json"
    fx = {"flag": "profiling", "targets": targets, "log_evidence": {t: "class gone" for t in targets}}
    if targeted:
        fx["rule"] = "targeted_keep_rule"
    tf.write_text(json.dumps({"keep_rule": {"1_net_pass_gain_min": 4,
                                            "3_max_passes_lost_on_always_pass_tasks": 2,
                                            "4_min_share_of_gained_passes_from_target_tasks": 0.75},
                              "targeted_keep_rule": {"applies_to": ["FX"], "1t_min_passing_target_runs": 4,
                                                     "1t_target_runs_total": 3 * len(targets),
                                                     "3_max_passes_lost_on_always_pass_tasks": 2},
                              "fixes": {"FX": fx}}))
    runs = [CMP._load_run(tmp_path, f"{p}-s{s}") for p in ("ref", "fix") for s in (42, 43, 44)]
    return CMP.decide(CMP.compare(runs), "FX", tf, runs=runs)


def test_decide_accepts_target_driven_gain(tmp_path):
    d = _decide(tmp_path, {"G1_01": 0, "G1_02": 0}, {"G1_01": 3, "G1_02": 2}, ["G1_01", "G1_02"])
    assert d["checks"]["1_net_gain"]["value"] == 5 and all(v["ok"] for v in d["checks"].values())
    assert d["verdict"].startswith("PENDING 4b") and set(d["4b_log_check_required_for"]) == {"G1_01", "G1_02"}


def test_decide_rejects_gain_not_from_targets(tmp_path):
    d = _decide(tmp_path, {"G1_01": 0, "G1_02": 0, "G2_01": 0}, {"G1_01": 1, "G1_02": 3, "G2_01": 3},
                ["G1_01"])
    assert d["checks"]["1_net_gain"]["ok"] and not d["checks"]["4_share_from_targets"]["ok"]
    assert d["verdict"].startswith("REJECT")


def test_decide_rejects_small_or_regressing_changes(tmp_path):
    d = _decide(tmp_path, {"G1_01": 0}, {"G1_01": 3}, ["G1_01"])                     # +3 only
    assert not d["checks"]["1_net_gain"]["ok"] and d["verdict"].startswith("REJECT")
    d = _decide(tmp_path / "b", {"G1_01": 0, "G1_02": 0}, {"G1_01": 3, "G1_02": 3, "G2_04": 1},
                ["G1_01", "G1_02"])                                                    # an always-pass task collapses
    assert d["checks"]["2_no_always_pass_collapse"]["value"] == ["G2_04"]
    assert not d["checks"]["2_no_always_pass_collapse"]["ok"]                          # 3/3 -> 1/3
    assert d["checks"]["3_lost_on_always_pass"]["value"] == 2 and d["checks"]["3_lost_on_always_pass"]["ok"]
    assert d["verdict"].startswith("REJECT")                                           # condition 2 alone rejects
    d = _decide(tmp_path / "c", {"G1_01": 0, "G1_02": 0}, {"G1_01": 3, "G1_02": 3, "G2_04": 2, "G2_03": 2,
                                                          "G2_02": 2}, ["G1_01", "G1_02"])
    assert d["checks"]["3_lost_on_always_pass"]["value"] == 3 and not d["checks"]["3_lost_on_always_pass"]["ok"]


def test_targeted_rule_judges_target_runs_only(tmp_path):
    # reference 2/6 on the targets; fix 4/6 -> automatic conditions met although net gain is only +2
    d = _decide(tmp_path, {"G1_01": 1, "G1_02": 1}, {"G1_01": 2, "G1_02": 2}, ["G1_01", "G1_02"], targeted=True)
    assert d["rule"] == "targeted_keep_rule" and set(d["checks"]) == {
        "1t_passing_target_runs", "2_no_always_pass_collapse", "3_lost_on_always_pass"}
    assert d["checks"]["1t_passing_target_runs"]["value"] == "4/6"
    assert d["checks"]["1t_passing_target_runs"]["reference"] == "2/6"
    assert d["verdict"].startswith("PENDING 4b")
    # every target is listed for the log check, with per-run facts
    assert set(d["4b_log_check_required_for"]) == {"G1_01", "G1_02"}
    assert len(d["target_run_facts"]) == 6 and {x["run"] for x in d["target_run_facts"]} == {
        "fix-s42", "fix-s43", "fix-s44"}
    assert "Target runs" in CMP.decision_markdown(d)


def test_targeted_rule_rejects(tmp_path):
    d = _decide(tmp_path, {"G1_01": 1, "G1_02": 1}, {"G1_01": 2, "G1_02": 1}, ["G1_01", "G1_02"], targeted=True)
    assert d["checks"]["1t_passing_target_runs"]["value"] == "3/6" and d["verdict"].startswith("REJECT")
    d = _decide(tmp_path / "b", {"G1_01": 1, "G1_02": 1}, {"G1_01": 3, "G1_02": 3, "G2_04": 1},
                ["G1_01", "G1_02"], targeted=True)                           # an always-pass task collapses
    assert d["checks"]["1t_passing_target_runs"]["ok"] and not d["checks"]["2_no_always_pass_collapse"]["ok"]
    assert d["verdict"].startswith("REJECT")


def test_real_targets_file_is_consistent():
    spec = json.loads((ROOT / "eval" / "fix_targets.json").read_text(encoding="utf-8"))
    tasks = {t["id"] for t in json.loads((ROOT / "eval" / "tasks.json").read_text(encoding="utf-8"))["tasks"]}
    assert set(spec["fixes"]) == {"F1", "F2F3", "F4"}
    for fx in spec["fixes"].values():
        assert set(fx["targets"]) <= tasks and set(fx["log_evidence"]) == set(fx["targets"])
    assert spec["keep_rule"]["1_net_pass_gain_min"] == 4
    assert spec["keep_rule"]["4_min_share_of_gained_passes_from_target_tasks"] == 0.75
    tr = spec["targeted_keep_rule"]
    assert spec["fixes"]["F2F3"]["rule"] == "targeted_keep_rule" and tr["applies_to"] == ["F2F3"]
    assert tr["1t_min_passing_target_runs"] == 4
    assert tr["1t_target_runs_total"] == 3 * len(spec["fixes"]["F2F3"]["targets"]) == 6
    assert tr["2_no_always_pass_task_drops_to_at_most"] == spec["keep_rule"]["2_no_always_pass_task_drops_to_at_most"]
    assert tr["3_max_passes_lost_on_always_pass_tasks"] == spec["keep_rule"]["3_max_passes_lost_on_always_pass_tasks"]
    assert "rule" not in spec["fixes"]["F1"] and "rule" not in spec["fixes"]["F4"]


def test_single_run_has_no_sd(tmp_path):
    _write_run(tmp_path, "a", 42, True, {"G1_01": True})
    c = CMP.compare([CMP._load_run(tmp_path, "a")])
    assert c["groups"][0]["K1_sd"] is None
    assert "± " not in CMP.to_markdown("t", c).split("\n")[6]


def test_missing_run_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        CMP._load_run(tmp_path, "nope")
