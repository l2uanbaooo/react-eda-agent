"""Open mode (GD7): only a data file is given; the agent does the EDA and writes the report.

Phase 1  the normal ReAct loop (agent.run_spec) with the fixed EDA task of
         prompts.OPEN_EDA_QUESTION, max cfg.open_max_steps steps; code runs in the
         sandbox, charts are saved with save_fig.
Phase 2  exactly ONE LLM call (same model), NO code execution: the model writes
         the Vietnamese report (7 template sections) from the profile, the output
         of every successful phase-1 step, its `answer` and its chart list.

After phase 2 a deterministic check (no LLM) lists the numbers of the report
that do not appear in what the agent's code printed (possible S1 errors).

Usage (from the project root):
    .venv\\Scripts\\python.exe open_mode.py --run-id open-full-s42 --file synthetic/sales.csv [--file ...]

Files: runs/<run_id>/{manifest.json, logs/<name>.jsonl, outputs/<name>/,
open/<name>/report_agent.md, open/<name>/writer_messages.json, open/<name>/open_result.json}
and the wrapped report runs/_reports/<run_id>/<name>/ (report.py).
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import prompts as P  # noqa: E402
from agent import TaskSpec, run_spec  # noqa: E402
from config import load_config  # noqa: E402
from data import profile_file  # noqa: E402
from llm import LLMError, OllamaClient  # noqa: E402
from sandbox.base import truncate_middle  # noqa: E402

SECTION_RE = re.compile(r"^##\s*([1-7])\.", re.M)
NUMBER_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|\.\d)")
PHASE2_NOTE = "Pha 2 là MỘT lượt gọi LLM duy nhất, không thực thi code."


def slug(dataset: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", dataset)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------
# Phase 1 output -> writer input
# ----------------------------------------------------------------------------
def successful_steps(log_path: Path) -> list[dict]:
    """Code and printed output of every phase-1 step whose code ran without error."""
    out = []
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("event") == "step" and (e.get("exec") or {}).get("ok"):
            out.append({"step": e["step"], "code": e.get("code") or "", "stdout": e.get("stdout") or ""})
    return out


def saved_figures(out_dir: Path) -> list[tuple[str, dict]]:
    if not Path(out_dir).is_dir():
        return []
    return [(f.stem, json.loads(f.read_text(encoding="utf-8"))) for f in sorted(Path(out_dir).glob("*.json"))]


def format_steps(steps: list[dict], budget: int) -> tuple[str, bool]:
    """Every step gets an equal share of the budget; code takes at most 40% of it."""
    if not steps:
        return "(no successful code step)", False
    overhead = 130                       # header + up to two "[... truncated]" markers + separator, per step
    share = max(200, (budget - overhead * len(steps)) // len(steps))
    parts, cut = [], False
    for s in steps:
        code = truncate_middle(s["code"].strip(), int(share * 0.4))
        out = s["stdout"].strip() or "(no output)"
        out_t = truncate_middle(out, max(100, share - len(code)))
        cut |= out_t != out or code != s["code"].strip()
        parts.append(f"[step {s['step']}] CODE:\n{code}\nOUTPUT:\n{out_t}")
    text = "\n\n".join(parts)
    if len(text) > budget:               # many steps: the 200-char floor can still overflow
        text, cut = truncate_middle(text, max(0, budget - 60)), True
    return text, cut


def writer_input_budget(cfg) -> int:
    """Characters available for the whole phase-2 prompt."""
    return int((cfg.num_ctx - cfg.writer_num_predict - 200) * cfg.writer_chars_per_token)


ANSWER_ASSIGN_RE = re.compile(r"^\s*answer\s*=", re.M)


def writer_guard(cfg) -> bool:
    """Items (2) no typed answer for the writer and (3) no report from an unfinished analysis:
    on with open_guard (which also blocks FINAL in agent.py) and with open_guard_lite (no FINAL block)."""
    return bool(cfg.open_guard or cfg.open_guard_lite or cfg.open_guard_v2)


def without_typed_answer(steps: list[dict]) -> list[dict]:
    """open_guard (2): the writer must not see the `answer` the model typed. In a step that assigns
    `answer`, the code is hidden and printed lines holding the answer dict (key_findings) are removed."""
    out = []
    for s in steps:
        if ANSWER_ASSIGN_RE.search(s["code"]):
            kept = [ln for ln in s["stdout"].splitlines() if "key_findings" not in ln]
            s = {**s, "code": "# (code that set `answer` omitted: the report uses executed output only)",
                 "stdout": "\n".join(kept)}
        out.append(s)
    return out


CLEANING_OPS = ["fillna", "dropna", "drop_duplicates", "drop(", "replace(", "astype", "to_numeric", "to_datetime",
                "str.lower", "str.strip", "query(", "clip(", "interpolate", "mask(", "where("]
ANALYSIS_OPS = ["describe", "corr(", "groupby", "value_counts", "quantile", "mean(", "median(", "std(", "agg(",
                "pivot", "crosstab", "skew", "isnull", "isna", "duplicated", "nunique"]


def code_actions(steps: list[dict], n_figures: int) -> str:
    """The harness's own list of what the executed code did (writer input of report_writer_v2).
    Steps that assign `answer` are skipped (their text is the model's own claim, not an operation)."""
    real = [s for s in steps if not ANSWER_ASSIGN_RE.search(s["code"])]
    lines = []
    for title, ops in (("Cleaning operations executed", CLEANING_OPS), ("Analysis operations executed", ANALYSIS_OPS)):
        found = [f"{op.rstrip('(')} (step {s['step']})" for s in real for op in ops if op in s["code"]]
        lines.append(f"- {title}: {', '.join(dict.fromkeys(found)) if found else 'none'}")
    lines.append(f"- Charts saved: {n_figures}")
    if n_figures == 0:
        lines.append("- => NO chart exists: section 6 must say so.")
    clean_steps = [s["step"] for s in real if any(op in s["code"] for op in CLEANING_OPS)]
    if not clean_steps:
        lines.append("- => NO data cleaning was applied by code: every statistic describes the raw data.")
    elif not any(s["step"] > clean_steps[0] and any(op in s["code"] for op in ANALYSIS_OPS) for s in real):
        lines.append("- => Cleaning was executed, but NO later step printed statistics: the numbers in the DATA PROFILE "
                     "describe the RAW data. Never say they were computed after cleaning.")
    if not any("corr(" in s["code"] for s in real):
        lines.append("- => Correlations were NOT computed by code in this analysis (they can only be quoted from the DATA PROFILE).")
    return "\n".join(lines)


def build_writer_messages(cfg, file_label: str, profile: str, steps: list[dict], answer, answer_found: bool,
                          figures: list[tuple[str, dict]], request: str | None = None) -> tuple[list[dict], dict]:
    from report import chart_card, _fig_title
    guard = writer_guard(cfg)
    if guard:
        steps = without_typed_answer(steps)
    fixed = sum(len(m["content"]) for m in P.report_writer_messages(
        "", "", "", "", "", guard=guard, actions="" if (guard and cfg.report_writer_v2) else None,
        request="x" * MAX_USER_PROMPT)) + 400
    room = writer_input_budget(cfg) - fixed - len(file_label)
    prof = truncate_middle(profile, min(3000, room // 4))
    if guard:
        ans = ""                                               # not given to the writer at all
    else:
        ans = json.dumps(answer, ensure_ascii=False, default=str) if answer_found else "(not set)"
        ans = truncate_middle(ans, 1500)
    charts = "\n".join(chart_card(f, _fig_title(f, name)) for name, f in figures) or "(no chart was saved)"
    charts = truncate_middle(charts, 1200)
    steps_text, cut = format_steps(steps, room - len(prof) - len(ans) - len(charts))
    actions = code_actions(steps, len(figures)) if (guard and cfg.report_writer_v2) else None
    msgs = P.report_writer_messages(file_label, prof, steps_text, ans, charts, guard=guard, actions=actions,
                                    request=request)
    info = {"prompt_chars": sum(len(m["content"]) for m in msgs), "budget_chars": writer_input_budget(cfg),
            "steps_included": len(steps), "steps_shortened": cut, "profile_shortened": prof != profile,
            "answer_given_to_writer": not guard, "writer_v2": actions is not None}
    return msgs, info


CJK_GLOSSARY = {"这些问题": "các vấn đề này", "填补": "điền", "因果": "nhân quả", "关系": "quan hệ", "相关": "tương quan",
                "数据": "dữ liệu", "缺失": "thiếu", "异常": "ngoại lệ", "平均": "trung bình", "分析": "phân tích",
                "结果": "kết quả", "图表": "biểu đồ"}


def fix_cjk(text: str) -> tuple[str, dict]:
    """Replace the Chinese words the writer model is known to slip into a Vietnamese report. Returns the text
    and {word: count} of what was replaced; anything not in the glossary stays and is flagged by cjk_flag."""
    done = {}
    for zh in sorted(CJK_GLOSSARY, key=len, reverse=True):
        n = text.count(zh)
        if n:
            text, done[zh] = text.replace(zh, CJK_GLOSSARY[zh]), n
    return text, done


CJK_RE = re.compile("[぀-ヿ㐀-䶿一-鿿가-힯]")


def cjk_flag(text: str) -> dict:
    """(4) Chinese/Japanese/Korean characters in a Vietnamese report (seen in open-full-s42)."""
    found = CJK_RE.findall(text)
    return {"cjk_chars": len(found), "cjk_sample": "".join(found[:20]), "cjk_flag": bool(found)}


def clean_report(text: str) -> str:
    """Remove a ```markdown fence around the whole reply, nothing else."""
    t = text.strip()
    m = re.match(r"^```(?:markdown|md)?\s*\n(.*)\n```\s*$", t, re.S)
    return (m.group(1) if m else t).strip() + "\n"


# ----------------------------------------------------------------------------
# Grounding check (deterministic): numbers of the report vs what the code printed
# ----------------------------------------------------------------------------
SCI_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?[eE][+-]?\d+(?!\w)")


def _numbers(text: str) -> list[tuple[str, float, int, bool]]:
    """(token, value, decimals, followed by %) for every number token. A scientific-notation token
    (2.069e+05) gets the decimals that match its precision (-2: tolerance 50)."""
    text = text.replace("−", "-")
    out = []
    for m in SCI_RE.finditer(text):
        mant, exp = re.split("[eE]", m.group(0))
        out.append((m.group(0), float(m.group(0)), (len(mant.split(".")[1]) if "." in mant else 0) - int(exp), False))
    text = SCI_RE.sub(" ", text)
    for m in NUMBER_RE.finditer(text):
        tok = m.group(0)
        dec = len(tok.split(".")[1]) if "." in tok else 0
        pct = text[m.end():m.end() + 2].lstrip().startswith("%")
        out.append((tok, float(tok.replace(",", "")), dec, pct))
    return out


def grounding(report_md: str, source_text: str) -> dict:
    """A report number is grounded when a printed number equals it after rounding to the
    report's decimals (a percentage may also match a printed proportion x 100)."""
    src = sorted({v for _, v, _, _ in _numbers(source_text)})

    def near(x: float, tol: float) -> bool:
        i = bisect.bisect_left(src, x - tol)
        return i < len(src) and src[i] <= x + tol

    body = "\n".join(line for line in report_md.splitlines() if not line.lstrip().startswith("#"))
    nums = _numbers(body)
    ungrounded = []
    for tok, v, dec, pct in nums:
        tol = 0.5 * 10 ** -dec + 1e-9
        if near(v, tol) or near(-v, tol) or (pct and near(v / 100, tol / 100)):
            continue
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", tok):         # Vietnamese thousands dots: 20.640 = 20640
            v2 = float(tok.replace(".", ""))
            if near(v2, 0.5 + 1e-9) or near(v2, 0.0005 * v2 + 1e-9):   # exact, or rounded to 4 significant digits
                continue
        ungrounded.append(tok + ("%" if pct else ""))
    return {"numbers": len(nums), "ungrounded": len(ungrounded), "ungrounded_tokens": ungrounded[:60],
            "method": "number tokens outside headings vs numbers printed by phase-1 code, the profile and `answer`; "
                      "match after rounding to the report's decimals"}


# ----------------------------------------------------------------------------
# One dataset
# ----------------------------------------------------------------------------
MAX_USER_PROMPT = 2000


def timing_summary(log_path: Path, phase2: dict | None, total_s: float) -> dict:
    """Where the time went: LLM vs code, tokens and speed (server-measured when Ollama reports it)."""
    calls = llm_s = gen_s = prompt_s = code_s = 0.0
    ptok = ctok = timeouts = 0
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("event") != "step" or not e.get("llm"):
            continue
        x = e["llm"]
        calls += 1
        llm_s += x.get("duration_s") or 0
        gen_s += x.get("eval_s") or 0
        prompt_s += x.get("prompt_eval_s") or 0
        ptok += x.get("prompt_tokens") or 0
        ctok += x.get("completion_tokens") or 0
        ex = e.get("exec") or {}
        code_s += ex.get("duration_s") or 0
        timeouts += bool(ex.get("timed_out"))
    p2 = phase2 or {}
    p2_s = p2.get("duration_s") or 0
    p2_tok = p2.get("completion_tokens") or 0
    rate = lambda tok, sec: round(tok / sec, 1) if tok and sec else None  # noqa: E731
    return {"total_s": total_s,
            "phase1": {"llm_calls": int(calls), "llm_s": round(llm_s, 1), "code_s": round(code_s, 1),
                       "prompt_tokens": ptok, "completion_tokens": ctok, "code_timeouts": timeouts,
                       "gen_tok_s": rate(ctok, gen_s) or rate(ctok, llm_s), "prompt_tok_s": rate(ptok, prompt_s),
                       "speed_source": "server" if gen_s else "wall clock (incl. network and prompt reading)"},
            "phase2": {"llm_s": round(p2_s, 1), "completion_tokens": p2_tok,
                       "gen_tok_s": rate(p2_tok, p2.get("eval_s")) or rate(p2_tok, p2_s)}}


def other_files(cfg, data_dir, rels: list[str] | None) -> list[tuple[str, str]]:
    """multi_file: (path inside the sandbox, short profile) of the other selected files. [] when the flag is off."""
    if not cfg.multi_file or not rels:
        return []
    from sandbox import sandbox_data_path
    out = []
    for rel in list(dict.fromkeys(rels))[: cfg.multi_file_max]:
        try:
            prof = profile_file(Path(data_dir) / rel, max_chars=cfg.multi_file_profile_chars)
        except Exception as e:                                          # noqa: BLE001 - the agent can still try
            prof = f"(profile failed: {type(e).__name__}: {e})"
        out.append((sandbox_data_path(cfg, data_dir, rel), prof))
    return out


def propose_plan(cfg, llm, data_dir, data_rel: str, request: str | None = None,
                 other_rels: list[str] | None = None) -> str:
    """plan_review: one LLM call (no code) -> a numbered Vietnamese plan of 3-5 steps for the user to edit."""
    if not cfg.plan_review:
        raise ValueError("propose_plan needs cfg.plan_review=True (app only)")
    profile = profile_file(Path(data_dir) / data_rel, max_chars=cfg.profile_max_chars)
    other = P.multi_file_text(other_files(cfg, data_dir, other_rels))
    out = llm.chat(P.plan_messages(Path(data_rel).name, profile, request, other), num_predict=800)
    return out.text.strip()


def run_open(cfg, llm, data_rel: str, run_dir: Path, name: str | None = None, user_prompt: str | None = None,
             on_event=None, other_rels: list[str] | None = None) -> dict:
    """Run both phases on datasets_dir/data_rel. Returns the open_result dict (also written to disk).
    other_rels (cfg.multi_file only): further files of datasets_dir the agent may load and join."""
    run_dir = Path(run_dir)
    name = name or slug(data_rel)
    ocfg = cfg.replace(max_steps=cfg.open_max_steps)
    user_prompt = (user_prompt or "").strip()[:MAX_USER_PROMPT] or None
    question = P.OPEN_EDA_QUESTION + (P.OPEN_USER_REQUEST_TASK.format(request=user_prompt) if user_prompt else "")
    others = other_files(cfg, cfg.datasets_dir, other_rels)
    extra = P.OPEN_EXTRA + ("\n" + P.multi_file_text(others) if others else "")
    spec = TaskSpec(name, question, data_rel, P.OPEN_ANSWER_FORMAT, extra)
    t0 = time.perf_counter()
    res, log_path, out_dir = run_spec(ocfg, llm, spec, run_dir, on_event=on_event)
    n_fig = len(saved_figures(out_dir))
    phase1 = {"status": res.status, "steps": res.steps, "max_steps": ocfg.max_steps, "n_exec": res.n_exec,
              "n_exec_ok": res.n_exec - res.n_exec_errors, "n_exec_errors": res.n_exec_errors,
              "n_repeated_code": res.n_repeated_code, "n_figures": n_fig, "open_guard": cfg.open_guard,
              "open_guard_lite": cfg.open_guard_lite,
              "n_final_refused": res.n_final_refused, "open_guard_v2": cfg.open_guard_v2,
              "guard_gave_up": res.guard_gave_up,
              "answer_found": res.answer_found, "answer": res.answer, "final_text": res.final_text,
              "llm_tokens": res.llm_tokens, "duration_s": res.duration_s, "agent_error": res.error}
    odir = run_dir / "open" / name
    odir.mkdir(parents=True, exist_ok=True)
    result = {"name": name, "dataset": data_rel, "run_id": run_dir.name, "model": cfg.model, "user_prompt": user_prompt,
              **({"other_files": [p for p, _ in others]} if others else {}),
              "phase1": phase1, "phase2": None, "grounding": None, "finished_at": None,
              "log": str(log_path.relative_to(run_dir)), "outputs": str(out_dir.relative_to(run_dir))}
    if res.status == "llm_error":                              # infrastructure: nothing to write from
        result["phase2"] = {"skipped": "phase 1 ended with an LLM outage"}
    elif writer_guard(cfg) and res.status != "final":          # (3) no 7-section report from an unfinished analysis
        notice = P.INCOMPLETE_REPORT_VI.format(status=res.status, steps=res.steps, max_steps=ocfg.max_steps,
                                               n_ok=phase1["n_exec_ok"], n_fig=n_fig)
        (odir / "report_agent.md").write_text(notice, encoding="utf-8", newline="\n")
        result["phase2"] = {"status": "incomplete", "llm_calls": 0, "code_executed": False,
                            "note": "phase 1 did not end with FINAL, so no report was written (open_guard/open_guard_lite)",
                            "sections_found": [], "sections_missing": list(range(1, 8)), **cjk_flag(notice)}
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"ts": _now(), "event": "phase2", **result["phase2"]}, ensure_ascii=False) + "\n")
    else:
        profile = profile_file(Path(cfg.datasets_dir) / data_rel, max_chars=cfg.profile_max_chars) \
            if cfg.profiling else "(profiling disabled)"
        steps = successful_steps(log_path)
        figures = saved_figures(out_dir)
        msgs, info = build_writer_messages(cfg, Path(data_rel).name, profile, steps, res.answer,
                                           res.answer_found, figures, request=user_prompt)
        (odir / "writer_messages.json").write_text(json.dumps(msgs, ensure_ascii=False, indent=1) + "\n",
                                                   encoding="utf-8")
        phase2 = {"llm_calls": 1, "code_executed": False, "note": PHASE2_NOTE, **info,
                  "num_predict": cfg.writer_num_predict, "num_ctx": cfg.num_ctx}
        if on_event:
            on_event({"event": "phase2_start", "prompt_chars": info["prompt_chars"]})
        try:
            out = llm.chat(msgs, num_predict=cfg.writer_num_predict)
        except LLMError as e:
            phase2.update(status="llm_error", error=str(e))
        else:
            report_md = clean_report(out.text)
            report_md, cjk_done = fix_cjk(report_md) if writer_guard(cfg) else (report_md, {})
            if cjk_done:
                (odir / "report_agent_raw.md").write_text(clean_report(out.text), encoding="utf-8", newline="\n")
            (odir / "report_agent.md").write_text(report_md, encoding="utf-8", newline="\n")
            sections = sorted({int(n) for n in SECTION_RE.findall(report_md)})
            used = (out.prompt_tokens or 0) + (out.completion_tokens or 0)
            phase2.update(status="ok", duration_s=out.duration_s, attempts=out.attempts,
                          eval_s=getattr(out, "eval_s", None), prompt_eval_s=getattr(out, "prompt_eval_s", None),
                          prompt_tokens=out.prompt_tokens, completion_tokens=out.completion_tokens,
                          done_reason=out.done_reason, reply_truncated=out.done_reason == "length",
                          context_full=used >= cfg.num_ctx, sections_found=sections,
                          sections_missing=[n for n in range(1, 8) if n not in sections], report_chars=len(report_md),
                          cjk_replaced=cjk_done, **cjk_flag(report_md))
            used_steps = without_typed_answer(steps) if writer_guard(cfg) else steps
            typed = [] if writer_guard(cfg) else [json.dumps(res.answer, ensure_ascii=False, default=str)]
            source = "\n".join([profile] + typed + [s["stdout"] for s in used_steps])
            result["grounding"] = grounding(report_md, source)
        result["phase2"] = phase2
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:   # phase 2 in the same task log
            f.write(json.dumps({"ts": _now(), "event": "phase2", **{k: v for k, v in phase2.items()}},
                               ensure_ascii=False, default=str) + "\n")
    result["total_duration_s"] = round(time.perf_counter() - t0, 1)
    result["timing"] = timing_summary(log_path, result.get("phase2"), result["total_duration_s"])
    result["finished_at"] = _now()
    (odir / "open_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
                                           encoding="utf-8")
    return result


# ----------------------------------------------------------------------------
# Run folder
# ----------------------------------------------------------------------------
def prepare_manifest(run_dir: Path, cfg) -> dict:
    from run_eval import eda_env, git_info
    path = run_dir / "manifest.json"
    session = {"at": _now(), "git": git_info(), "env": eda_env()}
    if path.exists():
        man = json.loads(path.read_text(encoding="utf-8"))
        if man.get("experiment_hash") != cfg.experiment_hash():
            raise SystemExit(f"{run_dir.name}: existing manifest has a different experiment; use a new --run-id")
        man.setdefault("sessions", []).append(session)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        man = {"run_id": run_dir.name, "mode": "open", "created": _now(), "experiment": cfg.experiment_dict(),
               "experiment_hash": cfg.experiment_hash(), "model": cfg.model, "sandbox": cfg.sandbox_mode,
               "git": session["git"], "sessions": [session],
               "phase2": PHASE2_NOTE + " Prompt: prompts.REPORT_WRITER_TEMPLATE."}
    path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Open mode: the agent analyses a file and writes the report")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--file", action="append", required=True, help="data file relative to datasets/ (repeatable)")
    ap.add_argument("--force", action="store_true", help="redo datasets that already have a result")
    ap.add_argument("--no-report", action="store_true", help="do not build the HTML report")
    args = ap.parse_args(argv)
    cfg = load_config()
    llm = OllamaClient(cfg)
    health = llm.health(warmup=False)
    if not health.get("ok"):
        print(f"LLM not ready: {health.get('error')}", file=sys.stderr)
        return 3
    run_dir = Path(cfg.runs_dir) / args.run_id
    prepare_manifest(run_dir, cfg)
    failed = 0
    for data_rel in args.file:
        name = slug(data_rel)
        done = run_dir / "open" / name / "open_result.json"
        if done.exists() and not args.force:
            prev = json.loads(done.read_text(encoding="utf-8"))
            if (prev.get("phase2") or {}).get("status") in ("ok", "incomplete"):
                print(f"{name}: already done, skipped")
                continue
        r = run_open(cfg, llm, data_rel, run_dir, name)
        p1, p2, g = r["phase1"], r["phase2"] or {}, r["grounding"] or {}
        print(f"{name}: phase1 {p1['status']} steps={p1['steps']} exec={p1['n_exec']} errors={p1['n_exec_errors']} "
              f"figures={p1['n_figures']} refused={p1['n_final_refused']} | "
              f"phase2 {p2.get('status', p2.get('skipped'))} sections_missing={p2.get('sections_missing')} "
              f"truncated={p2.get('reply_truncated')} cjk={p2.get('cjk_chars')} | numbers={g.get('numbers')} "
              f"ungrounded={g.get('ungrounded')} | {r['total_duration_s']}s")
        if p2.get("status") not in ("ok", "incomplete"):
            failed += 1
            if p1["status"] == "llm_error" or p2.get("status") == "llm_error":
                print("LLM outage: stopping; rerun the same command to resume", file=sys.stderr)
                return 4
            continue
        if not args.no_report:
            import report
            print("  report:", report.build_open_report(run_dir, name, data_rel, Path(cfg.datasets_dir),
                                                        Path(cfg.runs_dir) / "_reports"))
    return 0 if not failed else 5


if __name__ == "__main__":
    raise SystemExit(main())
