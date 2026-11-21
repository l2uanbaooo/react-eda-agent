"""Count how often reflexion actually changed a prompt (GD6).

agent.py records one lesson per failed execution when cfg.reflexion is on, and
a fix prompt carries the lessons of the EARLIER errors of the same task. So a
task with n lessons had n - 1 fix prompts with lessons in them; a task with 0
or 1 lesson ran with exactly the same prompts as with reflexion off.

Usage:
    .venv\\Scripts\\python.exe eval\\refl_count.py abl-base-refl-s42 abl-base-refl-s43 abl-base-refl-s44
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def count_run(run_dir: Path) -> dict:
    lessons_total, prompts_with_lessons, tasks = 0, 0, {}
    for f in sorted((Path(run_dir) / "results").glob("*.json")):
        res = json.loads(f.read_text(encoding="utf-8"))
        n = len(res.get("lessons") or [])
        lessons_total += n
        if n >= 2:
            prompts_with_lessons += n - 1
            tasks[res["task_id"]] = {"prompts_with_lessons": n - 1, "passed": res["passed"]}
    return {"run": Path(run_dir).name, "lessons_total": lessons_total,
            "prompts_with_lessons": prompts_with_lessons, "tasks": tasks,
            "passed_where_injected": sum(1 for t in tasks.values() if t["passed"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Count reflexion lessons that reached a prompt")
    ap.add_argument("runs", nargs="+", help="run ids under runs/")
    args = ap.parse_args(argv)
    from config import load_config
    runs_dir = Path(load_config().runs_dir)
    for r in args.runs:
        c = count_run(runs_dir / r)
        print(f"{c['run']}: lessons={c['lessons_total']} prompts_with_lessons={c['prompts_with_lessons']} "
              f"tasks={sorted(c['tasks'])} passed_where_injected={c['passed_where_injected']}/{len(c['tasks'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
