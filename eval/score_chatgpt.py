"""Score the manual ChatGPT Code Interpreter runs and compare with the agent (spec section 11).

Usage (from the project root, after filling eval/chatgpt_results.xlsx):
    .venv\\Scripts\\python.exe eval\\score_chatgpt.py

Reads the workbook (never writes to it: it may be open in Excel) and writes
eval/chatgpt_compare.md and eval/chatgpt_compare.json with two SEPARATE tables:

* MAIN: the 12 pre-registered tasks (chatgpt_subset in tasks.json). ChatGPT is
  scored on its ANSWER_JSON: line with the same checkers as the agent; G5 plot
  tasks are scored for BOTH sides with the same manual checklist c1..c6.
  Agent = the final configuration (full), 3 runs (seeds 42/43/44).
* HARD: the 5 tasks of eval/chatgpt_hard_subset.json, chosen AFTER seeing the
  agent fail. Error analysis only: never pooled into the main rate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import checkers as C  # noqa: E402
import make_chatgpt_template as T  # noqa: E402
import score as S  # noqa: E402

GT_FILE = ROOT / "datasets" / "ground_truth.json"
OUT_MD = ROOT / "eval" / "chatgpt_compare.md"
OUT_JSON = ROOT / "eval" / "chatgpt_compare.json"
ITEMS = ("c1", "c2", "c3", "c4", "c5")       # c6 is recorded only (spec 11.5)


# ----------------------------------------------------------------------------
# Workbook
# ----------------------------------------------------------------------------
def read_sheet(wb, name: str) -> list[dict]:
    if name not in wb.sheetnames:
        return []
    rows = list(wb[name].iter_rows(values_only=True))
    header = [str(h) if h is not None else "" for h in rows[0]]
    return [{h: (v.strip() if isinstance(v, str) else v) for h, v in zip(header, r)}
            for r in rows[1:] if any(v not in (None, "") for v in r)]


def _blank(v) -> bool:
    return v is None or str(v).strip() == ""


# ----------------------------------------------------------------------------
# Scoring one entry
# ----------------------------------------------------------------------------
def applicable_items(task: dict) -> list[str]:
    """Required checklist items for this plot task: c4 only with groups, c5 only with a time axis."""
    p = task.get("params", {})
    items = ["c1", "c2", "c3"]
    if int(p.get("n_traces", 1) or 1) > 1:
        items.append("c4")
    if str(p.get("x_kind", "")).startswith("date"):
        items.append("c5")
    return items


def checklist_verdict(task: dict, row: dict) -> tuple[str, str]:
    """PASS = every applicable required item is 1 (spec 11.5)."""
    req = applicable_items(task)
    vals = {c: ("" if _blank(row.get(c)) else str(row.get(c)).strip().upper().removesuffix(".0")) for c in ITEMS}
    missing = [c for c in req if vals[c] not in ("1", "0")]
    if missing:
        return "NOT_SCORED", f"checklist items not filled with 1/0: {missing}"
    failed = [c for c in req if vals[c] == "0"]
    return ("FAIL", f"checklist items = 0: {failed}") if failed else ("PASS", f"checklist {'/'.join(req)} all 1")


def score_chatgpt_row(task: dict, row: dict, gt: dict) -> dict:
    out = {"task_id": task["id"], "group": task["group"], "checker": task["checker"],
           "chatgpt_model": row.get("chatgpt_model"), "run_date": str(row.get("run_date") or "") or None,
           "n_visible_errors": row.get("n_visible_errors"), "transcript": row.get("transcript"),
           "notes": row.get("notes")}
    ran = not all(_blank(row.get(k)) for k in ("run_date", "answer_line", "final_text", *ITEMS, "notes"))
    if not ran:
        return {**out, "status": "NOT_RUN", "reason": "row not filled yet"}
    if task["checker"] == "plot":
        status, reason = checklist_verdict(task, row)
        return {**out, "status": status, "reason": reason}
    found, value = C.parse_answer_text(row.get("answer_line"))
    if not found:
        why = "no ANSWER_JSON line" if _blank(row.get("answer_line")) else "ANSWER_JSON line is not valid JSON"
        return {**out, "status": "NO_ANSWER", "reason": why}
    chk = C.check(task, value, gt, final_text=row.get("final_text"))
    return {**out, "status": chk.status, "reason": chk.reason, "answer": value}


# ----------------------------------------------------------------------------
# Agent side
# ----------------------------------------------------------------------------
def load_agent(runs_dir: Path, runs: list[str]) -> dict:
    """{task_id: [result per run]} for the final configuration."""
    by_task: dict[str, list[dict]] = {}
    for r in runs:
        for res in S.load_results(runs_dir / r):
            by_task.setdefault(res["task_id"], []).append({**res, "run_id": r})
    return by_task


def agent_entry(task: dict, results: list[dict], checklist: list[dict]) -> dict:
    scored = [r for r in results if not r.get("infra_error")]
    auto = sum(bool(r["passed"]) for r in scored)
    entry = {"auto_passes": auto, "runs": len(scored),
             "failed_exec_mean": round(sum(r["n_exec_errors"] for r in scored) / len(scored), 2) if scored else None}
    if task["checker"] != "plot":
        entry.update(compare_passes=auto, compare_status="SCORED")
        return entry
    rows = {r["run_id"]: r for r in checklist if r.get("task_id") == task["id"]}
    verdicts, agree = [], 0
    for r in scored:
        v, _ = checklist_verdict(task, rows.get(r["run_id"], {}))
        verdicts.append({"run_id": r["run_id"], "checklist": v, "auto": "PASS" if r["passed"] else "FAIL"})
        agree += v == ("PASS" if r["passed"] else "FAIL")
    complete = bool(verdicts) and all(v["checklist"] in ("PASS", "FAIL") for v in verdicts)
    entry.update(checklist=verdicts, compare_passes=sum(v["checklist"] == "PASS" for v in verdicts),
                 compare_status="SCORED" if complete else "NOT_SCORED", auto_checklist_agreement=agree)
    return entry


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def build_report(wb, tasks: list[dict], gt: dict, hard_spec: dict, agent: dict, agent_runs: list[str]) -> dict:
    by_id = {t["id"]: t for t in tasks}
    checklist = read_sheet(wb, "checklist_agent")
    main_rows = {r["task_id"]: r for r in read_sheet(wb, "results")}
    hard_rows = {r["task_id"]: r for r in read_sheet(wb, "hard_results")}
    main_ids = [t["id"] for t in tasks if t.get("chatgpt_subset")]
    hard_ids = [h["id"] for h in hard_spec["tasks"]]
    if set(main_ids) & set(hard_ids):
        raise ValueError("hard subset overlaps the main comparison")

    main = []
    for tid in main_ids:
        t = by_id[tid]
        main.append({"chatgpt": score_chatgpt_row(t, main_rows.get(tid, {}), gt),
                     "agent": agent_entry(t, agent.get(tid, []), checklist)})
    cg_ok = [m["chatgpt"]["status"] in ("PASS", "FAIL", "NO_ANSWER") for m in main]
    ag_ok = [m["agent"]["compare_status"] == "SCORED" for m in main]
    cg = [m for m, ok in zip(main, cg_ok) if ok]
    ag = [m for m, ok in zip(main, ag_ok) if ok]
    totals = {
        "complete": all(cg_ok) and all(ag_ok),
        "chatgpt": S.rate(sum(m["chatgpt"]["status"] == "PASS" for m in cg), len(cg)),
        "agent_task_runs": S.rate(sum(m["agent"]["compare_passes"] for m in ag), sum(m["agent"]["runs"] for m in ag)),
        "agent_auto_K1_on_subset": S.rate(sum(m["agent"]["auto_passes"] for m in main),
                                          sum(m["agent"]["runs"] for m in main)),
        "not_run_or_not_scored": [m["chatgpt"]["task_id"] for m, ok in zip(main, cg_ok) if not ok]
                                 + [f"agent:{m['chatgpt']['task_id']}" for m, ok in zip(main, ag_ok) if not ok],
    }
    by_group: dict[str, dict] = {}
    for m, c_ok, a_ok in zip(main, cg_ok, ag_ok):
        g = by_group.setdefault(m["chatgpt"]["group"], {"chatgpt_pass": 0, "chatgpt_n": 0,
                                                         "agent_pass": 0, "agent_n": 0})
        if c_ok:
            g["chatgpt_n"] += 1
            g["chatgpt_pass"] += m["chatgpt"]["status"] == "PASS"
        if a_ok:
            g["agent_n"] += m["agent"]["runs"]
            g["agent_pass"] += m["agent"]["compare_passes"]
    g5 = [m["agent"] for m in main if "checklist" in m["agent"]]
    agreement = {"agree": sum(a["auto_checklist_agreement"] for a in g5), "n": sum(len(a["checklist"]) for a in g5)}

    meta = {h["id"]: h for h in hard_spec["tasks"]}
    hard = []
    for tid in hard_ids:
        a = agent.get(tid, [])
        hard.append({"chatgpt": score_chatgpt_row(by_id[tid], hard_rows.get(tid, {}), gt),
                     "agent_passes": f"{sum(bool(r['passed']) for r in a)}/{len(a)}",
                     "agent_error_classes": meta[tid]["agent_error_classes"],
                     "agent_failure": meta[tid]["agent_failure"],
                     "chatgpt_error_classes": None})   # filled by hand after reading the transcript
    entries = main + hard
    models = sorted({str(x["chatgpt"]["chatgpt_model"]) for x in entries if x["chatgpt"]["chatgpt_model"]})
    dates = sorted({x["chatgpt"]["run_date"] for x in entries if x["chatgpt"]["run_date"]})
    return {"agent_runs": agent_runs, "chatgpt_models": models, "run_dates": dates,
            "main": main, "main_totals": totals, "main_by_group": by_group,
            "agent_g5_auto_vs_checklist": agreement, "hard": hard, "hard_selection": hard_spec["selection"]}


def _pct(r: dict) -> str:
    if r["rate"] is None:
        return "n/a"
    return f"{r['rate']:.1%} ({r['k']}/{r['n']}; 95% CI {r['ci95'][0]:.0%}-{r['ci95'][1]:.0%})"


def _cell(x) -> str:
    return "" if x is None else str(x).replace("|", "/").replace("\n", " ")[:100]


def to_markdown(rep: dict) -> str:
    t = rep["main_totals"]
    lines = ["# Agent vs ChatGPT Code Interpreter", "",
             f"Agent: final configuration (full), runs {', '.join(rep['agent_runs'])}, temperature 0.1. "
             f"ChatGPT: one run per task; model shown in the UI: {', '.join(rep['chatgpt_models']) or 'n/a'}; "
             f"run date(s): {', '.join(rep['run_dates']) or 'n/a'}.", "",
             "## Main comparison: 12 pre-registered tasks (chatgpt_subset, fixed in GD2)", ""]
    if not t["complete"]:
        lines += [f"**INCOMPLETE** - not run / not scored: {', '.join(t['not_run_or_not_scored'])}", ""]
    lines += ["| Task | Group | Checker | Agent (3 runs) | ChatGPT (1 run) | ChatGPT reason | ChatGPT visible errors | "
              "Agent failed exec / run |", "|---|---|---|---|---|---|---|---|"]
    for m in rep["main"]:
        c, a = m["chatgpt"], m["agent"]
        ag = f"{a['compare_passes']}/{a['runs']}" if a["compare_status"] == "SCORED" else "NOT_SCORED"
        if "checklist" in a:
            ag += f" (checklist; auto checker {a['auto_passes']}/{a['runs']})"
        lines.append(f"| {c['task_id']} | {c['group']} | {c['checker']} | {ag} | {c['status']} | {_cell(c['reason'])} | "
                     f"{_cell(c['n_visible_errors'])} | {a['failed_exec_mean']} |")
    agr = rep["agent_g5_auto_vs_checklist"]
    lines += ["", f"- ChatGPT: {_pct(t['chatgpt'])} of tasks.",
              f"- Agent: {_pct(t['agent_task_runs'])} of task-runs (G5 by the manual checklist, other tasks by the checker).",
              f"- Agent official K1 on these 12 tasks (automatic checker for every task): {_pct(t['agent_auto_K1_on_subset'])}.",
              f"- Agent G5: automatic checker and manual checklist agree on {agr['agree']}/{agr['n']} charts.",
              "- Small samples (12 tasks, ChatGPT 1 run each): a difference of one or two tasks is within noise.",
              "- G1_02: the agent's pre-profiling lists the sheets; ChatGPT gets no such hint (SPEC section 13).", "",
              "| Group | Agent | ChatGPT |", "|---|---|---|"]
    for g, v in sorted(rep["main_by_group"].items()):
        lines.append(f"| {g} | {v['agent_pass']}/{v['agent_n']} | {v['chatgpt_pass']}/{v['chatgpt_n']} |")
    lines += ["", "## Secondary: error analysis on 5 tasks chosen AFTER seeing the agent fail", "",
              f"> {rep['hard_selection']}",
              "> Not pooled into any rate above. Question: does ChatGPT make the same error classes (S1-S5)?", "",
              "| Task | Agent (3 runs) | Agent error class | ChatGPT (1 run) | ChatGPT reason | ChatGPT error class | "
              "Transcript |", "|---|---|---|---|---|---|---|"]
    for h in rep["hard"]:
        c = h["chatgpt"]
        lines.append(f"| {c['task_id']} | {h['agent_passes']} | {', '.join(h['agent_error_classes'])} | {c['status']} | "
                     f"{_cell(c['reason'])} | {h['chatgpt_error_classes'] or 'to classify from transcript'} | "
                     f"{_cell(c['transcript'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score the ChatGPT workbook and compare with the agent")
    ap.add_argument("--xlsx", default=str(T.OUT_FILE))
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out-md", default=str(OUT_MD))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args(argv)
    from openpyxl import load_workbook
    wb = load_workbook(args.xlsx, read_only=True, data_only=True)
    rep = build_report(wb, T.load_tasks(), json.loads(GT_FILE.read_text(encoding="utf-8")),
                       json.loads(T.HARD_FILE.read_text(encoding="utf-8")),
                       load_agent(Path(args.runs_dir), T.AGENT_RUNS), T.AGENT_RUNS)
    md = to_markdown(rep)
    Path(args.out_md).write_text(md, encoding="utf-8", newline="\n")
    Path(args.out_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str) + "\n",
                                   encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
