"""eval/score_chatgpt.py: ChatGPT rows scored with the same checkers, G5 by the
same checklist for both sides, main (12) and hard (5) tables kept apart."""
import json
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import checkers as C  # noqa: E402
import make_chatgpt_template as T  # noqa: E402
import score_chatgpt as SC  # noqa: E402

TASKS = {t["id"]: t for t in T.load_tasks()}
GT = json.loads((ROOT / "datasets" / "ground_truth.json").read_text(encoding="utf-8"))


def _fill(ws, task_id, **values):
    header = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        if row[0].value == task_id:
            for k, v in values.items():
                row[header.index(k)].value = v
            return
    raise KeyError(task_id)


def _fill_checklist(ws, task_id, run_id, **values):
    header = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        if row[0].value == task_id and row[1].value == run_id:
            for k, v in values.items():
                row[header.index(k)].value = v
            return
    raise KeyError((task_id, run_id))


def _agent_runs(runs_dir: Path, passes: dict):
    """passes: {task_id: [bool per run]} for the 3 full runs; other tasks pass."""
    ids = [t for t, x in TASKS.items() if x.get("chatgpt_subset")] + ["G2_06", "G4_03", "G4_04", "G6_02", "G6_03"]
    for k, run in enumerate(T.AGENT_RUNS):
        d = runs_dir / run / "results"
        d.mkdir(parents=True)
        for tid in ids:
            ok = passes.get(tid, [True] * 3)[k]
            (d / f"{tid}.json").write_text(json.dumps({"task_id": tid, "passed": ok, "infra_error": False,
                                                       "n_exec_errors": 0 if ok else 2}), encoding="utf-8")


def test_applicable_checklist_items():
    assert SC.applicable_items(TASKS["G5_01"]) == ["c1", "c2", "c3", "c5"]          # time axis, no groups
    assert SC.applicable_items(TASKS["G5_03"]) == ["c1", "c2", "c3", "c4", "c5"]    # groups + time axis
    t = TASKS["G5_01"]
    assert SC.checklist_verdict(t, {"c1": 1, "c2": 1, "c3": 1, "c4": "NA", "c5": 1.0})[0] == "PASS"
    assert SC.checklist_verdict(t, {"c1": 1, "c2": 0, "c3": 1, "c5": 1})[0] == "FAIL"
    assert SC.checklist_verdict(t, {"c1": 1, "c2": 1, "c3": 1, "c5": "NA"})[0] == "NOT_SCORED"  # c5 required


def test_score_rows_with_the_same_checkers():
    right = json.dumps(C.expected_for(TASKS["G2_01"], GT))
    r = SC.score_chatgpt_row(TASKS["G2_01"], {"run_date": "2026-11-22", "answer_line": f"**ANSWER_JSON:** {right}"}, GT)
    assert r["status"] == "PASS"
    r = SC.score_chatgpt_row(TASKS["G4_01"], {"run_date": "2026-11-22", "answer_line": "ANSWER_JSON: 3"}, GT)
    assert r["status"] == "FAIL"
    r = SC.score_chatgpt_row(TASKS["G4_01"], {"run_date": "2026-11-22", "answer_line": "ANSWER_JSON: {oops"}, GT)
    assert r["status"] == "NO_ANSWER" and "not valid JSON" in r["reason"]
    assert SC.score_chatgpt_row(TASKS["G4_01"], {}, GT)["status"] == "NOT_RUN"


def test_report_keeps_main_and_hard_apart(tmp_path):
    xlsx = tmp_path / "chatgpt_results.xlsx"
    T.build(xlsx)
    wb = load_workbook(xlsx)
    res, hard, ck = wb["results"], wb["hard_results"], wb["checklist_agent"]
    _fill(res, "G2_01", run_date="2026-11-22", chatgpt_model="model-x",
          answer_line=f"ANSWER_JSON: {json.dumps(C.expected_for(TASKS['G2_01'], GT))}", n_visible_errors=1)
    _fill(res, "G4_01", run_date="2026-11-22", answer_line="ANSWER_JSON: 3")
    _fill(res, "G5_01", run_date="2026-11-22", c1="1", c2="1", c3="1", c4="NA", c5="1", c6="0")
    _fill(hard, "G4_03", run_date="2026-11-22", answer_line=f"ANSWER_JSON: {C.expected_for(TASKS['G4_03'], GT)}",
          transcript="G4_03.md")
    for run in T.AGENT_RUNS:
        _fill_checklist(ck, "G5_01", run, c1="1", c2="1", c3="1", c4="NA", c5="0" if run == "abl-full-s44" else "1")
    wb.save(xlsx)
    _agent_runs(tmp_path / "runs", {"G4_02": [False, True, False], "G4_03": [False] * 3})

    md_path, json_path = tmp_path / "out.md", tmp_path / "out.json"
    assert SC.main(["--xlsx", str(xlsx), "--runs-dir", str(tmp_path / "runs"),
                    "--out-md", str(md_path), "--out-json", str(json_path)]) == 0
    rep = json.loads(json_path.read_text(encoding="utf-8"))
    main = {m["chatgpt"]["task_id"]: m for m in rep["main"]}
    assert len(main) == 12 and len(rep["hard"]) == 5
    assert {h["chatgpt"]["task_id"] for h in rep["hard"]}.isdisjoint(main)
    # ChatGPT: G2_01 PASS, G4_01 FAIL, G5_01 PASS by checklist; the other 9 not run yet
    t = rep["main_totals"]
    assert t["chatgpt"]["k"] == 2 and t["chatgpt"]["n"] == 3 and not t["complete"]
    # agent G5_01 by the checklist: 2/3 (s44 has c5 = 0) although the automatic checker gave 3/3
    a = main["G5_01"]["agent"]
    assert a["compare_passes"] == 2 and a["auto_passes"] == 3 and a["auto_checklist_agreement"] == 2
    assert main["G5_03"]["agent"]["compare_status"] == "NOT_SCORED"        # agent checklist not filled
    assert "agent:G5_03" in t["not_run_or_not_scored"]
    assert main["G4_02"]["agent"]["compare_passes"] == 1
    # the hard table never enters the main rate
    h = {x["chatgpt"]["task_id"]: x for x in rep["hard"]}
    assert h["G4_03"]["chatgpt"]["status"] == "PASS" and h["G4_03"]["agent_passes"] == "0/3"
    assert h["G2_06"]["chatgpt"]["status"] == "NOT_RUN" and h["G4_03"]["agent_error_classes"] == ["S2"]
    md = md_path.read_text(encoding="utf-8")
    assert "## Main comparison: 12 pre-registered tasks" in md and "INCOMPLETE" in md
    assert "chosen AFTER seeing the agent fail" in md and "Not pooled" in md
    assert md.index("Main comparison") < md.index("Secondary")
