"""Compare configurations over repeated runs (GD6 ablation and fixes).

Each run folder = one configuration x one seed. Runs are grouped by their
experiment settings WITHOUT the seed, so "same config, seeds 42/43/44" form one
group and the spread across seeds is the run-to-run variation.

Usage:
    .venv\\Scripts\\python.exe eval\\compare.py abl-base-s42 abl-base-s43 abl-base-s44 ^
        abl-prof-s42 abl-prof-s43 abl-prof-s44 abl-full-s42 abl-full-s43 abl-full-s44 --out ablation

Writes runs/_compare/<out>/compare.md and compare.json. The FIRST group given is
the reference for the paired per-task comparison. Numbers come only from the
result files (score.summarize); nothing is extrapolated.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import score as S  # noqa: E402
from config import load_config  # noqa: E402

GROUP_IGNORE = {"seed"}


def _load_run(runs_dir: Path, run_id: str) -> dict:
    run_dir = runs_dir / run_id
    man_path = run_dir / "manifest.json"
    if not man_path.exists():
        raise FileNotFoundError(f"{run_id}: no manifest.json (not an eval run?)")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    results = S.load_results(run_dir)
    if not results:
        raise FileNotFoundError(f"{run_id}: no results")
    return {"run_id": run_id, "manifest": manifest, "results": results, "summary": S.summarize(results)}


def _group_key(manifest: dict) -> str:
    exp = {k: v for k, v in manifest["experiment"].items() if k not in GROUP_IGNORE}
    return json.dumps(exp, sort_keys=True)


def _sd(xs: list[float]) -> float | None:
    return round(statistics.stdev(xs), 4) if len(xs) >= 2 else None


def _label(exp: dict, ref: dict) -> str:
    diff = {k: v for k, v in exp.items() if k not in GROUP_IGNORE and ref.get(k) != v}
    return "reference" if not diff else ", ".join(f"{k}={v}" for k, v in sorted(diff.items()))


def compare(runs: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in runs:
        groups.setdefault(_group_key(r["manifest"]), []).append(r)
    ordered = list(groups.values())
    ref_exp = ordered[0][0]["manifest"]["experiment"]
    all_tasks = sorted({res["task_id"] for r in runs for res in r["results"]})
    out_groups = []
    for members in ordered:
        k1 = [m["summary"]["K1_task_completion"]["rate"] for m in members]
        strict = [m["summary"]["K1_strict_answer_variable_only"]["rate"] for m in members]
        inc_k = sum(m["summary"]["K2_self_debug"]["k"] for m in members)
        inc_n = sum(m["summary"]["K2_self_debug"]["n"] for m in members)
        pass_count = {t: 0 for t in all_tasks}
        seen = {t: 0 for t in all_tasks}
        for m in members:
            for res in m["results"]:
                if res["infra_error"]:
                    continue
                seen[res["task_id"]] += 1
                pass_count[res["task_id"]] += int(res["passed"])
        exp = members[0]["manifest"]["experiment"]
        # run-to-run instability: tasks that neither always pass nor always fail across seeds
        unstable = sorted(t for t in all_tasks if seen[t] >= 2 and 0 < pass_count[t] < seen[t])
        out_groups.append({
            "label": _label(exp, ref_exp),
            "runs": [m["run_id"] for m in members],
            "seeds": [m["manifest"]["experiment"].get("seed") for m in members],
            "sandboxes": sorted({sb for m in members for sb in m["summary"]["sandboxes"]}),
            "git_commits": sorted({c for m in members for c in m["summary"].get("git_commits", [])}
                                  | {(m["manifest"].get("git") or {}).get("commit") for m in members} - {None}),
            "unstable_tasks": unstable,
            "always_pass": sum(1 for t in all_tasks if seen[t] and pass_count[t] == seen[t]),
            "always_fail": sum(1 for t in all_tasks if seen[t] and pass_count[t] == 0),
            "n_scored": [m["summary"]["n_scored"] for m in members],
            "K1_mean": round(statistics.mean(k1), 4), "K1_sd": _sd(k1), "K1_min": min(k1), "K1_max": max(k1),
            "K1_strict_mean": round(statistics.mean(strict), 4),
            "K2_pooled": S.rate(inc_k, inc_n),
            "failed_exec_per_task_mean": round(statistics.mean(
                m["summary"]["E2_retries"]["failed_executions_per_task_mean"] for m in members), 3),
            "repeated_code_mean": round(statistics.mean(
                m["summary"]["E2_retries"]["repeated_code_total"] for m in members), 2),
            "pass_count": pass_count, "seen": seen,
            "experiment": exp,
        })
    ref = out_groups[0]
    for g in out_groups[1:]:
        delta = {t: g["pass_count"][t] - ref["pass_count"][t] for t in all_tasks}
        g["paired_vs_reference"] = {
            "tasks_better": sorted(t for t, d in delta.items() if d > 0),
            "tasks_worse": sorted(t for t, d in delta.items() if d < 0),
            "net_pass_change": sum(delta.values()),
            "delta": {t: d for t, d in delta.items() if d},
        }
    return {"groups": out_groups, "tasks": all_tasks}


TARGETS_FILE = ROOT / "eval" / "fix_targets.json"


def _target_run_facts(runs: list[dict], targets: set) -> list[dict]:
    """Per fix run of a target task: the facts a 4b log check starts from."""
    out = []
    for r in runs:
        for res in r["results"]:
            if res["task_id"] in targets:
                out.append({"run": r["run_id"], "task": res["task_id"], "passed": res["passed"],
                            "status": res["status"], "n_repeated_code": res.get("n_repeated_code", 0),
                            "answer_type": type(res.get("answer")).__name__,
                            "reason": (res.get("check") or {}).get("reason", "")[:120]})
    return sorted(out, key=lambda x: (x["task"], x["run"]))


def decide(c: dict, fix: str, targets_file: Path = TARGETS_FILE, runs: list[dict] | None = None) -> dict:
    """Apply the pre-registered keep rule (eval/fix_targets.json): group 0 =
    reference, group 1 = the fix. A fix with "rule": "targeted_keep_rule" is
    judged on its target runs (1t) instead of conditions 1 and 4. Condition 4b
    (error class gone in the logs) cannot be automated: the runs to read are
    listed for a manual check (with per-run facts when `runs` is given)."""
    spec = json.loads(Path(targets_file).read_text(encoding="utf-8"))
    fx = spec["fixes"][fix]
    rule_name = fx.get("rule", "keep_rule")
    rule = spec[rule_name]
    if len(c["groups"]) != 2:
        raise ValueError("--decide needs exactly two groups: reference and fix")
    ref, new = c["groups"]
    tasks, targets = c["tasks"], set(fx["targets"])
    delta = {t: new["pass_count"][t] - ref["pass_count"][t] for t in tasks}
    always_pass = [t for t in tasks if ref["seen"][t] and ref["pass_count"][t] == ref["seen"][t]]
    lost_on_always = sum(max(0, -delta[t]) for t in always_pass)
    collapsed = [t for t in always_pass if new["seen"][t] and new["pass_count"][t] * 3 <= new["seen"][t]]
    common = {
        "2_no_always_pass_collapse": {"value": collapsed, "need": "none at <= 1/3", "ok": not collapsed},
        "3_lost_on_always_pass": {"value": lost_on_always,
                                  "need": f"<= {rule['3_max_passes_lost_on_always_pass_tasks']}",
                                  "ok": lost_on_always <= rule["3_max_passes_lost_on_always_pass_tasks"]},
    }
    if rule_name == "targeted_keep_rule":
        if fix not in rule["applies_to"]:
            raise ValueError(f"{fix} is not listed in targeted_keep_rule.applies_to")
        passed_t = sum(new["pass_count"][t] for t in targets)
        seen_t = sum(new["seen"][t] for t in targets)
        need, total = rule["1t_min_passing_target_runs"], rule["1t_target_runs_total"]
        checks = {"1t_passing_target_runs": {
            "value": f"{passed_t}/{seen_t}", "reference": f"{sum(ref['pass_count'][t] for t in targets)}/"
                                                          f"{sum(ref['seen'][t] for t in targets)}",
            "need": f">= {need}/{total}", "ok": seen_t == total and passed_t >= need}, **common}
        to_verify = {t: {"criterion": fx["log_evidence"][t], "runs": new["runs"]} for t in sorted(targets)}
    else:
        gained = sum(d for d in delta.values() if d > 0)
        gained_targets = sum(d for t, d in delta.items() if d > 0 and t in targets)
        share = gained_targets / gained if gained else 0.0
        checks = {
            "1_net_gain": {"value": sum(delta.values()), "need": f">= {rule['1_net_pass_gain_min']}",
                           "ok": sum(delta.values()) >= rule["1_net_pass_gain_min"]},
            **common,
            "4_share_from_targets": {"value": round(share, 3), "gained": gained, "gained_on_targets": gained_targets,
                                     "need": f">= {rule['4_min_share_of_gained_passes_from_target_tasks']}",
                                     "ok": gained > 0 and share >= rule["4_min_share_of_gained_passes_from_target_tasks"]},
        }
        to_verify = {t: {"criterion": fx["log_evidence"][t], "runs": new["runs"]}
                     for t in sorted(targets) if delta.get(t, 0) > 0}
    same_seeds = sorted(ref["seeds"]) == sorted(new["seeds"])
    automatic_ok = all(v["ok"] for v in checks.values()) and same_seeds
    fix_runs = [r for r in (runs or []) if r["run_id"] in new["runs"]]
    return {"fix": fix, "flag": fx["flag"], "rule": rule_name, "targets": sorted(targets), "checks": checks,
            "same_seeds": same_seeds, "4b_log_check_required_for": to_verify,
            "target_run_facts": _target_run_facts(fix_runs, targets),
            "verdict": ("PENDING 4b LOG CHECK (automatic conditions met)" if automatic_ok
                        else "REJECT: keep the flag OFF")}


def decision_markdown(d: dict) -> str:
    lines = ["", f"## Decision for {d['fix']} (flag `{d['flag']}`), rule `{d.get('rule', 'keep_rule')}` "
                 "from eval/fix_targets.json", "",
             f"Targets: {', '.join(d['targets'])}; same seeds as reference: {d['same_seeds']}", "",
             "| Condition | Value | Needed | OK |", "|---|---|---|---|"]
    for name, v in d["checks"].items():
        lines.append(f"| {name} | {v['value']} | {v['need']} | {'yes' if v['ok'] else 'NO'} |")
    lines += ["", f"**Verdict: {d['verdict']}**", ""]
    if d["4b_log_check_required_for"]:
        lines.append("4b - read these logs and confirm the target error class is gone:")
        lines += [f"- {t}: {x['criterion']} (runs: {', '.join(x['runs'])})"
                  for t, x in d["4b_log_check_required_for"].items()]
    if d.get("target_run_facts"):
        lines += ["", "Target runs (facts from the result files; the logs still have to be read):", "",
                  "| Task | Run | Passed | Status | Repeated code | answer type | Checker reason |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {x['task']} | {x['run']} | {x['passed']} | {x['status']} | {x['n_repeated_code']} | "
                  f"{x['answer_type']} | {x['reason'].replace('|', '/')} |" for x in d["target_run_facts"]]
    return "\n".join(lines) + "\n"


def to_markdown(name: str, c: dict) -> str:
    lines = [f"# Comparison: {name}", "",
             "Each group = one configuration; runs inside a group differ only by seed.",
             "K1 sd = sample standard deviation across seeds (n=1 run: no sd).", "",
             "| Group | Runs (seeds) | Sandbox | K1 mean ± sd [min-max] | K1-strict mean | K2 pooled | "
             "Failed exec/task | Repeated code/run |", "|---|---|---|---|---|---|---|---|"]
    for g in c["groups"]:
        sd = f" ± {g['K1_sd']:.1%}" if g["K1_sd"] is not None else ""
        k2 = g["K2_pooled"]
        k2s = "n/a" if k2["rate"] is None else f"{k2['rate']:.1%} ({k2['k']}/{k2['n']})" + (
            " small" if k2["small_sample"] else "")
        lines.append(f"| {g['label']} | {len(g['runs'])} ({', '.join(map(str, g['seeds']))}) | "
                     f"{', '.join(g['sandboxes'])} | {g['K1_mean']:.1%}{sd} [{g['K1_min']:.1%}-{g['K1_max']:.1%}] | "
                     f"{g['K1_strict_mean']:.1%} | {k2s} | {g['failed_exec_per_task_mean']} | "
                     f"{g['repeated_code_mean']} |")
    lines += ["", "## Run-to-run stability inside each group (same config, different seeds)", "",
              "| Group | Always PASS | Always FAIL | Changed PASS/FAIL between seeds | Commits |",
              "|---|---|---|---|---|"]
    for g in c["groups"]:
        commits = ", ".join(x[:7] for x in g["git_commits"]) or "n/a"
        multi = " **MULTIPLE**" if len(g["git_commits"]) > 1 else ""
        lines.append(f"| {g['label']} | {g['always_pass']} | {g['always_fail']} | "
                     f"{len(g['unstable_tasks'])}: {', '.join(g['unstable_tasks']) or '-'} | {commits}{multi} |")
    lines += ["", "## Paired per-task change vs the first group (sum of passes over seeds)", ""]
    for g in c["groups"][1:]:
        p = g["paired_vs_reference"]
        lines.append(f"- **{g['label']}**: net {p['net_pass_change']:+d}; better {p['tasks_better'] or '-'}; "
                     f"worse {p['tasks_worse'] or '-'}")
    lines += ["", "## Passes per task (passes / scored runs)", "",
              "| Task | " + " | ".join(g["label"] for g in c["groups"]) + " |",
              "|---|" + "---|" * len(c["groups"])]
    for t in c["tasks"]:
        lines.append(f"| {t} | " + " | ".join(f"{g['pass_count'][t]}/{g['seen'][t]}" for g in c["groups"]) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare configurations over repeated runs")
    ap.add_argument("runs", nargs="+", help="run ids under runs/ (first group = reference)")
    ap.add_argument("--out", required=True, help="name of the comparison folder under runs/_compare/")
    ap.add_argument("--decide", default=None, help="fix id in eval/fix_targets.json (e.g. F1): apply the keep rule")
    args = ap.parse_args(argv)
    runs_dir = Path(load_config().runs_dir)
    runs = [_load_run(runs_dir, r) for r in args.runs]
    c = compare(runs)
    if args.decide:
        c["decision"] = decide(c, args.decide, runs=runs)
    out = runs_dir / "_compare" / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = to_markdown(args.out, c) + (decision_markdown(c["decision"]) if args.decide else "")
    (out / "compare.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
