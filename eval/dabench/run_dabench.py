"""Run the unchanged agent on the pre-registered DABench sample, then score it with the official rule.

    .venv\\Scripts\\python.exe eval\\dabench\\run_dabench.py --run-id dabench-full-s42          # run (resumable)
    .venv\\Scripts\\python.exe eval\\dabench\\run_dabench.py --run-id dabench-full-s42 --score-only

Results: runs/<run-id>/results/DAB_<id>.json, summary in runs/<run-id>/dabench_summary.{json,md}.
A run id is never reused with another configuration, sample or benchmark copy (no overwrite).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "eval", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import dabench as D  # noqa: E402
import fetch  # noqa: E402
import run_eval as RE  # noqa: E402
from agent import run_spec  # noqa: E402
from config import load_config  # noqa: E402
from llm import OllamaClient  # noqa: E402
from sandbox.base import SandboxError  # noqa: E402
from score import wilson  # noqa: E402


class Mismatch(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def prepare_manifest(run_dir: Path, cfg, sample: dict, session: dict) -> dict:
    current = {"experiment_hash": cfg.experiment_hash(), "experiment": cfg.experiment_dict(),
               "sandbox": cfg.sandbox_mode, "model": cfg.model,
               "sample_sha256": _sha(D.SAMPLE_FILE), "checksums_sha256": _sha(fetch.CHECKSUMS),
               "benchmark_commit": fetch.COMMIT}
    path = run_dir / "manifest.json"
    if path.exists():
        man = json.loads(path.read_text(encoding="utf-8"))
        diffs = [k for k in ("experiment_hash", "sample_sha256", "checksums_sha256", "benchmark_commit")
                 if man.get(k) != current[k]]
        if diffs:
            raise Mismatch(f"run {run_dir.name} was started with a different setup ({', '.join(diffs)}); "
                           "use a new --run-id")
        man.setdefault("sessions", []).append(session)
    else:
        man = {"run_id": run_dir.name, "kind": "dabench", "created": session["at"], **current,
               "questions": [D.task_id(i) for i in sample["ids"]], "git": session["git"], "env": session["env"],
               "sessions": [session], "python": sys.version.split()[0]}
    RE.atomic_write_json(path, man)
    return man


def evaluate_question(cfg, llm, q: dict, label: dict, run_dir: Path, git: dict | None) -> dict:
    t0 = time.perf_counter()
    res, log_path, out_dir = run_spec(cfg, llm, D.to_spec(q), run_dir)
    infra = res.status == "llm_error"
    predicted, source = D.extract_answers(res.status, res.answer_found, res.answer, res.final_text)
    sc = D.score_question(predicted, label)
    if res.status != "final":
        sc["error"] = f"no_final:{res.status}"
    return {"task_id": D.task_id(q["id"]), "dabench_id": q["id"], "level": q["level"], "concepts": q["concepts"],
            "file": q["file_name"], "status": res.status, "infra_error": infra,
            "correct": bool(sc["correct"]) and not infra, **{k: sc[k] for k in
            ("correctness", "n_sub", "n_sub_correct", "missing", "wrong", "error")},
            "label": label, "predicted": predicted, "answer_source": source,
            "answer": res.answer, "answer_found": res.answer_found, "final_text": res.final_text,
            "steps": res.steps, "n_exec": res.n_exec, "n_exec_errors": res.n_exec_errors,
            "n_repeated_code": res.n_repeated_code, "incidents": res.incidents, "llm_tokens": res.llm_tokens,
            "duration_s": round(time.perf_counter() - t0, 3), "model": cfg.model,
            "experiment_hash": cfg.experiment_hash(), "git_commit": (git or {}).get("commit"),
            "git_dirty": (git or {}).get("dirty"), "log": str(log_path.relative_to(run_dir)),
            "finished_at": RE._now()}


def run(cfg, run_id: str, llm=None, ids: list[int] | None = None, sleep=time.sleep, log=print) -> dict:
    problems = fetch.verify(Path(cfg.datasets_dir) / D.DATA_REL)
    if problems:
        log("BENCHMARK FILES NOT OK: " + "; ".join(problems[:5]) + " -> run eval/dabench/fetch.py")
        return {"exit_code": 2, "stopped": "benchmark_files"}
    sample = D.load_sample()
    if sample["questions_sha256"] != D.questions_sha256(cfg.datasets_dir):
        log("questions file differs from the one the sample was drawn from")
        return {"exit_code": 2, "stopped": "benchmark_files"}
    questions, labels = D.load_bench(cfg.datasets_dir)
    ids = ids if ids is not None else sample["ids"]
    run_dir = Path(cfg.runs_dir) / run_id
    session = {"at": RE._now(), "git": RE.git_info(), "env": RE.eda_env()}
    try:
        prepare_manifest(run_dir, cfg, sample, session)
    except Mismatch as e:
        log(f"REFUSED: {e}")
        return {"exit_code": 6, "stopped": "config_mismatch"}
    if (session["git"] or {}).get("dirty"):
        log("WARNING: uncommitted changes in the working tree; results cannot be tied to one commit")
    llm = llm or OllamaClient(cfg)
    health = llm.health(warmup=True)
    if not health.get("ok"):
        log(f"LLM not ready: {health.get('error')}")
        return {"exit_code": 3, "stopped": "llm_not_ready"}
    results_dir = run_dir / "results"

    def done(i):
        p = results_dir / f"{D.task_id(i)}.json"
        return p.exists() and not json.loads(p.read_text(encoding="utf-8")).get("infra_error")

    todo = [i for i in ids if not done(i)]
    log(f"run {run_id}: {len(ids)} questions, {len(ids) - len(todo)} already done, {len(todo)} to run "
        f"(sandbox={cfg.sandbox_mode}, model={cfg.model}, experiment={cfg.experiment_hash()})")
    n_run = 0
    for k, i in enumerate(todo, start=1):
        log(f"[{k}/{len(todo)}] {D.task_id(i)} ({questions[i]['level']}) ...")
        for attempt in (1, 2):
            try:
                result = evaluate_question(cfg, llm, questions[i], labels[i], run_dir, session["git"])
            except SandboxError as e:
                log(f"SANDBOX PROBLEM: {e}")
                return {"exit_code": 5, "stopped": "sandbox_error", "ran": n_run}
            RE.atomic_write_json(results_dir / f"{D.task_id(i)}.json", result)
            if not result["infra_error"]:
                break
            if attempt == 2 or not RE._wait_for_llm(llm, cfg, sleep, log):
                log("LLM still unreachable: stopping; re-run the same command to resume.")
                return {"exit_code": 4, "stopped": "llm_outage", "ran": n_run}
        n_run += 1
        log(f"   -> {'RIGHT' if result['correct'] else 'WRONG'} {result['n_sub_correct']}/{result['n_sub']} "
            f"status={result['status']} source={result['answer_source']} {result['duration_s']:.0f}s")
    return {"exit_code": 0, "stopped": None, "ran": n_run, "run_dir": str(run_dir)}


# ----------------------------------------------------------------------------
# Summary (pre-registered: primary = question accuracy with Wilson 95% CI)
# ----------------------------------------------------------------------------
def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)] if lo is not None else None}


def summarize(run_dir: Path, expected: list[int] | None = None) -> dict:
    run_dir = Path(run_dir)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "results").glob("DAB_*.json"))]
    expected = expected if expected is not None else D.load_sample()["ids"]
    have = {r["dabench_id"] for r in rows}
    scored = [r for r in rows if not r["infra_error"]]
    out = {"run_id": run_dir.name, "planned": len(expected), "scored": len(scored),
           "not_run": sorted(set(expected) - have), "infra_errors": sum(r["infra_error"] for r in rows),
           "complete": len(scored) == len(expected) and not set(expected) - have,
           "question_accuracy": _rate(sum(r["correct"] for r in scored), len(scored)),
           "subquestion_accuracy": _rate(sum(r["n_sub_correct"] for r in scored), sum(r["n_sub"] for r in scored)),
           "by_level": {lv: _rate(sum(r["correct"] for r in scored if r["level"] == lv),
                                  sum(r["level"] == lv for r in scored)) for lv in D.LEVELS},
           "by_concept": {}, "errors": {}, "answer_source": {}}
    for r in scored:
        for c in r["concepts"]:
            k, n = out["by_concept"].get(c, (0, 0))
            out["by_concept"][c] = (k + r["correct"], n + 1)
        if r["error"]:
            key = r["error"].split(":")[0]
            out["errors"][key] = out["errors"].get(key, 0) + 1
        out["answer_source"][r["answer_source"]] = out["answer_source"].get(r["answer_source"], 0) + 1
    out["by_concept"] = {c: _rate(k, n) for c, (k, n) in sorted(out["by_concept"].items())}
    return out


def summary_md(s: dict) -> str:
    def fmt(x):
        if not x["n"]:
            return "chưa đo"
        lo, hi = x["ci95"]
        return f"{100 * x['rate']:.1f}% ({x['k']}/{x['n']}; KTC 95% Wilson {100 * lo:.1f}–{100 * hi:.1f}%)"
    lines = [f"# DABench: {s['run_id']}", "",
             "Benchmark ngoài: InfiAgent-DABench da-dev, mẫu đăng ký trước (eval/dabench/PREREGISTRATION.md).",
             "Chấm theo luật gốc: chuỗi giống hệt hoặc hai số lệch < 1e-6; câu đúng khi mọi câu con đúng.", "",
             f"- Trạng thái: {'đủ' if s['complete'] else 'CHƯA ĐỦ'} ({s['scored']}/{s['planned']} câu đã chấm; "
             f"lỗi hạ tầng: {s['infra_errors']}; chưa chạy: {len(s['not_run'])})",
             f"- **Tỉ lệ đúng theo câu (chỉ số chính): {fmt(s['question_accuracy'])}**",
             f"- Tỉ lệ đúng theo câu con: {fmt(s['subquestion_accuracy'])}", "",
             "| Độ khó | Kết quả |", "|---|---|"]
    lines += [f"| {lv} | {fmt(x)} |" for lv, x in s["by_level"].items()]
    lines += ["", "| Khái niệm | Kết quả |", "|---|---|"]
    lines += [f"| {c} | {fmt(x)} |" for c, x in s["by_concept"].items()]
    lines += ["", "Phân loại lỗi (theo câu): "
              + (", ".join(f"{k} {v}" for k, v in sorted(s["errors"].items())) or "không có"),
              "Nguồn đáp án: " + (", ".join(f"{k} {v}" for k, v in sorted(s["answer_source"].items())) or "-")]
    return "\n".join(lines) + "\n"


def write_summary(run_dir: Path) -> dict:
    s = summarize(run_dir)
    RE.atomic_write_json(Path(run_dir) / "dabench_summary.json", s)
    (Path(run_dir) / "dabench_summary.md").write_text(summary_md(s), encoding="utf-8", newline="\n")
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the agent on the pre-registered DABench sample")
    ap.add_argument("--run-id", required=True, help="folder under runs/ (reuse it to resume)")
    ap.add_argument("--score-only", action="store_true", help="only (re)write the summary of an existing run")
    args = ap.parse_args(argv)
    cfg = load_config()
    run_dir = Path(cfg.runs_dir) / args.run_id
    if not args.score_only:
        out = run(cfg, args.run_id)
        if out["exit_code"]:
            return out["exit_code"]
    s = write_summary(run_dir)
    print(summary_md(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
