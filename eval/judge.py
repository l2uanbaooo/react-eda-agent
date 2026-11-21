"""Report-quality judging (E4), protocol in eval/judge_rubric.md.

Usage (from the project root):
    .venv\\Scripts\\python.exe eval\\judge.py prepare          # prompt files for ChatGPT + score sheet
    .venv\\Scripts\\python.exe eval\\judge.py qwen             # Qwen judge, 2 runs per report (resumable)
    .venv\\Scripts\\python.exe eval\\judge.py analyze          # needs the 3 human scores first

Two sets, reported separately:
* open-lite-s42 (main, demo configuration): 5 complete reports; ChatGPT x2, Qwen x2, human x1 on 3 reports
* open-full-s42 (pre-registered set): 6 reports; ChatGPT x1, Qwen x2
Qwen scores are written to eval/judge_qwen.json and are NOT printed: `analyze`
refuses to run until the 3 human scores are in the sheet (blind human scoring).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EVAL = ROOT / "eval"
PROMPT_FILE = EVAL / "judge_prompt.txt"
PROMPTS_DIR = EVAL / "judge_prompts"
SHEET = EVAL / "judge_calibration.xlsx"
QWEN_FILE = EVAL / "judge_qwen.json"
ANALYSIS_FILE = EVAL / "judge_analysis.md"
CRITERIA = ("c1", "c2", "c3", "c4", "c5", "c6")
LITE, FULL = "open-lite-s42", "open-full-s42"
LITE_REPORTS = ["synthetic_eu_sales_csv", "synthetic_hr_xlsx", "synthetic_sales_csv",
                "synthetic_sensors_tsv", "synthetic_transactions_parquet"]
FULL_REPORTS = LITE_REPORTS[:2] + ["synthetic_clinic_messy_xlsx"] + LITE_REPORTS[2:]
SETS = {LITE: {"reports": LITE_REPORTS, "chatgpt_repeats": 2, "label": "bộ chính (demo)"},
        FULL: {"reports": FULL_REPORTS, "chatgpt_repeats": 1, "label": "bộ đã đăng ký"}}
HUMAN = sorted(random.Random(42).sample(sorted(LITE_REPORTS), 3))      # registered in judge_rubric.md
SHEET_COLS = ["report_id", "set", "judge", "repeat", *CRITERIA, "total", "run_date", "model", "comment"]


def report_id(run: str, name: str) -> str:
    return f"{run}_{name}"


def all_reports() -> list[tuple[str, str]]:
    return [(run, name) for run, s in SETS.items() for name in s["reports"]]


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
def judge_input(runs_dir: Path, run: str, name: str) -> str:
    return (Path(runs_dir) / "_reports" / run / name / "report_judge.md").read_text(encoding="utf-8")


def fill_prompt(report_text: str) -> str:
    """Single replace: the prompt contains JSON braces, so no str.format."""
    return PROMPT_FILE.read_text(encoding="utf-8").replace("{report}", report_text.strip())


def build_prompts(runs_dir: Path, out_dir: Path = PROMPTS_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for run, name in all_reports():
        p = out_dir / f"{report_id(run, name)}.txt"
        p.write_text(fill_prompt(judge_input(runs_dir, run, name)), encoding="utf-8", newline="\n")
        paths.append(p)
    return paths


# ----------------------------------------------------------------------------
# Score sheet (ChatGPT + human, filled by hand)
# ----------------------------------------------------------------------------
def sheet_rows() -> list[list]:
    rows = []
    for run, s in SETS.items():
        for name in s["reports"]:
            for k in range(1, s["chatgpt_repeats"] + 1):
                rows.append([report_id(run, name), run, "chatgpt", k])
    rows += [[report_id(LITE, name), LITE, "human", 1] for name in HUMAN]
    return rows


def _has_manual(path: Path) -> bool:
    if not path.exists():
        return False
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True)["scores"]
    for row in ws.iter_rows(min_row=2, values_only=True):
        if any(v not in (None, "") for v in row[4:]):
            return True
    return False


def make_sheet(path: Path = SHEET, force: bool = False) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font
    if _has_manual(path) and not force:
        raise FileExistsError(f"{path} already has scores; use --force to overwrite")
    wb = Workbook()
    ws = wb.active
    ws.title = "scores"
    ws.append(SHEET_COLS)
    for r in sheet_rows():
        ws.append(r + [None] * (len(SHEET_COLS) - len(r)))
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.column_dimensions["A"].width = 46
    ins = wb.create_sheet("instructions")
    for line in [
        "Chấm chất lượng báo cáo (eval/judge_rubric.md). Điền c1..c6 bằng số nguyên 1-5; 'total' để trống (script tự cộng).",
        "ChatGPT: mỗi dòng 'chatgpt' là MỘT chat mới (tắt Memory và Custom instructions); dán nguyên file",
        "eval/judge_prompts/<report_id>.txt; copy JSON trả về vào c1..c6 và comment; ghi run_date và tên model hiển thị.",
        "open-lite-s42: 2 lần mỗi báo cáo (repeat 1 và 2, hai chat khác nhau). open-full-s42: 1 lần.",
        "Chấm tay (judge = human): 3 báo cáo đã chọn bằng seed 42. Chấm TRƯỚC khi xem bất kỳ điểm judge nào;",
        "đọc file prompt tương ứng và chấm theo đúng rubric trong đó. model = 'human'.",
    ]:
        ins.append([line])
    ins.column_dimensions["A"].width = 120
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def read_sheet(path: Path = SHEET) -> list[dict]:
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True, data_only=True)["scores"]
    rows = list(ws.iter_rows(values_only=True))
    out = []
    for r in rows[1:]:
        d = dict(zip(rows[0], r))
        scores = {c: d.get(c) for c in CRITERIA}
        if all(v not in (None, "") for v in scores.values()):
            d.update({c: int(float(v)) for c, v in scores.items()})
            d["filled"] = True
        else:
            d["filled"] = False
        out.append(d)
    return out


# ----------------------------------------------------------------------------
# Qwen judge
# ----------------------------------------------------------------------------
_OBJ_RE = re.compile(r"\{.*\}", re.S)


def parse_judge_reply(text: str) -> tuple[dict | None, str | None]:
    """The JSON object of a judge reply -> ({c1..c6, comment}, None) or (None, error)."""
    m = _OBJ_RE.search(text or "")
    if not m:
        return None, "no JSON object in the reply"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    out = {}
    for c in CRITERIA:
        v = obj.get(c)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or not 1 <= v <= 5:
            return None, f"{c} is not an integer 1-5: {v!r}"
        out[c] = int(v)
    out["comment"] = str(obj.get("comment", ""))[:600]
    return out, None


def run_qwen(cfg, llm, runs_dir: Path, repeats: int = 2, out_file: Path = QWEN_FILE, log=print) -> dict:
    data = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    data.setdefault("meta", {"judge_model": cfg.judge_model, "temperature": cfg.judge_temperature,
                             "prompt_file": "eval/judge_prompt.txt", "repeats": repeats})
    results = data.setdefault("results", {})
    for run, name in all_reports():
        rid = report_id(run, name)
        prompt = fill_prompt(judge_input(runs_dir, run, name))
        for k in range(1, repeats + 1):
            key = f"{rid}#{k}"
            if key in results and results[key].get("scores"):
                continue
            entry = {"report_id": rid, "set": run, "repeat": k, "attempts": []}
            for _attempt in (1, 2):                      # SPEC 12: parse error -> retry once
                t0 = time.perf_counter()
                out = llm.chat([{"role": "user", "content": prompt}], num_predict=400)
                scores, err = parse_judge_reply(out.text)
                entry["attempts"].append({"error": err, "reply": out.text[:1500],
                                          "duration_s": round(time.perf_counter() - t0, 1)})
                if scores:
                    entry["scores"] = scores
                    break
            entry["judge_error"] = None if entry.get("scores") else entry["attempts"][-1]["error"]
            entry["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            results[key] = entry
            out_file.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            log(f"{key}: {'ok' if entry.get('scores') else 'judge_error'}")     # scores are not printed
    return data


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def factcheck() -> dict[str, dict]:
    """{report_id: {claims, correct, wrong, wrong_share, ghost_charts}} for both sets."""
    out = {}
    full = json.loads((EVAL / "open_full_factcheck_counts.json").read_text(encoding="utf-8"))["reports"]
    for name, v in full.items():
        w = v["sai"] + v["bia"]
        out[report_id(FULL, name)] = {"claims": v["claims"], "correct": v["correct"], "wrong": w,
                                      "wrong_share": round(w / v["claims"], 3), "ghost_charts": v["ghost_charts"]}
    claims = json.loads((EVAL / "open_lite_claims.json").read_text(encoding="utf-8"))
    for name in LITE_REPORTS:
        ds = name.replace("synthetic_", "").rsplit("_", 1)[0]
        cs = [c for c in claims if c["dataset"] == ds]
        w = sum(c["label"] in ("SAI", "BỊA") for c in cs)
        out[report_id(LITE, name)] = {"claims": len(cs), "correct": sum(c["label"].startswith("Đ") for c in cs),
                                      "wrong": w, "wrong_share": round(w / len(cs), 3) if cs else None,
                                      "ghost_charts": False}
    return out


def _total(s: dict) -> int:
    return sum(s[c] for c in CRITERIA)


def _spearman(xs: list, ys: list) -> float | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    from scipy.stats import spearmanr
    return round(float(spearmanr(xs, ys).statistic), 3)


def _pairs_stats(a: list[dict], b: list[dict]) -> dict:
    """Agreement of two score lists (same reports, same order), per criterion."""
    diffs = [abs(x[c] - y[c]) for x, y in zip(a, b) for c in CRITERIA]
    if not diffs:
        return {"n": 0}
    return {"n": len(a), "exact": round(sum(d == 0 for d in diffs) / len(diffs), 3),
            "within_1": round(sum(d <= 1 for d in diffs) / len(diffs), 3),
            "mae": round(statistics.mean(diffs), 3)}


def analyze(rows: list[dict], qwen: dict, fc: dict, force: bool = False) -> dict:
    human = [r for r in rows if r["judge"] == "human"]
    if not force and not (human and all(r["filled"] for r in human)):
        raise PermissionError("the 3 human scores are not in the sheet yet: score them blind first")
    by: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if r["filled"]:
            by.setdefault((r["report_id"], r["judge"]), []).append({c: r[c] for c in CRITERIA})
    for e in (qwen.get("results") or {}).values():
        if e.get("scores"):
            by.setdefault((e["report_id"], "qwen"), []).append(e["scores"])
    per_report = {}
    for run, name in all_reports():
        rid = report_id(run, name)
        d = {"set": run, **fc.get(rid, {})}
        for j in ("chatgpt", "qwen", "human"):
            ss = by.get((rid, j), [])
            d[j] = {"n": len(ss), "total_mean": round(statistics.mean(_total(s) for s in ss), 2) if ss else None,
                    "by_criterion": {c: round(statistics.mean(s[c] for s in ss), 2) for c in CRITERIA} if ss else None}
        per_report[rid] = d
    out = {"per_report": per_report, "sets": {}}
    for run in SETS:
        rids = [report_id(run, n) for n in SETS[run]["reports"]]
        s = {}
        for j in ("chatgpt", "qwen"):
            have = [r for r in rids if per_report[r][j]["total_mean"] is not None
                    and per_report[r].get("wrong_share") is not None]
            s[f"spearman_{j}_total_vs_wrong_share"] = _spearman([per_report[r][j]["total_mean"] for r in have],
                                                               [per_report[r]["wrong_share"] for r in have])
            s[f"{j}_n_reports"] = len(have)
        both = [r for r in rids if per_report[r]["chatgpt"]["total_mean"] is not None
                and per_report[r]["qwen"]["total_mean"] is not None]
        s["spearman_chatgpt_vs_qwen_total"] = _spearman([per_report[r]["chatgpt"]["total_mean"] for r in both],
                                                        [per_report[r]["qwen"]["total_mean"] for r in both])
        for j in ("chatgpt", "qwen"):
            reps = [by[(r, j)] for r in rids if len(by.get((r, j), [])) >= 2]
            s[f"{j}_repeat_agreement"] = _pairs_stats([x[0] for x in reps], [x[1] for x in reps])
        out["sets"][run] = s
    hum = [r for r in (report_id(LITE, n) for n in HUMAN) if by.get((r, "human"))]
    out["human_vs"] = {j: _pairs_stats([by[(r, "human")][0] for r in hum if by.get((r, j))],
                                       [{c: statistics.mean(s[c] for s in by[(r, j)]) for c in CRITERIA}
                                        for r in hum if by.get((r, j))])
                       for j in ("chatgpt", "qwen")}
    return out


def to_markdown(a: dict) -> str:
    lines = ["# Kết quả chấm chất lượng báo cáo (E4)", "",
             "Protocol: `eval/judge_rubric.md`. Điểm tổng = c1 + ... + c6 (6-30). Đối chiếu sự thật: "
             "`eval/OPEN_FACTCHECK_s42.md`, `eval/OPEN_FACTCHECK_lite_s42.md`. Judge không thấy dữ liệu, "
             "nên không kiểm được độ đúng của con số.", ""]

    def cell(d, j):
        return "-" if d[j]["total_mean"] is None else f"{d[j]['total_mean']} ({d[j]['n']})"

    for run, s in a["sets"].items():
        lines += [f"## {run} ({SETS[run]['label']})", "",
                  "| Báo cáo | ChatGPT (TB tổng, n) | Qwen (TB tổng, n) | Tay | Khẳng định | SAI+BỊA | Tỉ lệ SAI+BỊA | Biểu đồ ma |",
                  "|---|---|---|---|---|---|---|---|"]
        for rid, d in a["per_report"].items():
            if d["set"] == run:
                lines.append(f"| {rid.replace(run + '_', '')} | {cell(d, 'chatgpt')} | {cell(d, 'qwen')} | "
                             f"{cell(d, 'human')} | {d.get('claims')} | {d.get('wrong')} | {d.get('wrong_share')} | "
                             f"{'có' if d.get('ghost_charts') else 'không'} |")
        lines += ["", f"- Spearman (điểm ChatGPT, tỉ lệ SAI+BỊA): {s['spearman_chatgpt_total_vs_wrong_share']} "
                      f"(n = {s['chatgpt_n_reports']}); Qwen: {s['spearman_qwen_total_vs_wrong_share']} "
                      f"(n = {s['qwen_n_reports']}). Nếu judge phản ánh độ đúng, hệ số phải âm. n rất nhỏ: chỉ để mô tả.",
                  f"- Spearman ChatGPT với Qwen (điểm tổng): {s['spearman_chatgpt_vs_qwen_total']}.",
                  f"- 2 lần chấm của ChatGPT: {s['chatgpt_repeat_agreement']}; Qwen: {s['qwen_repeat_agreement']} "
                  "(exact / within_1 = tỉ lệ ô tiêu chí trùng hoặc lệch tối đa 1; mae = lệch tuyệt đối trung bình).", ""]
    lines += ["## Chấm tay so với judge (3 báo cáo của open-lite-s42)", "",
              f"- ChatGPT: {a['human_vs']['chatgpt']}", f"- Qwen: {a['human_vs']['qwen']}", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Report-quality judging (E4)")
    ap.add_argument("action", choices=["prepare", "qwen", "analyze"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args(argv)
    from config import load_config
    cfg = load_config()
    runs_dir = Path(cfg.runs_dir)
    if args.action == "prepare":
        paths = build_prompts(runs_dir)
        print(f"wrote {len(paths)} prompt files to {PROMPTS_DIR}")
        try:
            print("sheet:", make_sheet(force=args.force))
        except FileExistsError as e:
            print(f"sheet not rewritten: {e}")
        print("human scoring (seed 42):", ", ".join(HUMAN))
        return 0
    if args.action == "qwen":
        from llm import OllamaClient
        llm = OllamaClient(cfg, model=cfg.judge_model, temperature=cfg.judge_temperature)
        h = llm.health(warmup=False)
        if not h.get("ok"):
            print(f"judge model not ready: {h.get('error')}", file=sys.stderr)
            return 3
        d = run_qwen(cfg, llm, runs_dir, args.repeats)
        n_err = sum(1 for e in d["results"].values() if not e.get("scores"))
        print(f"qwen: {len(d['results'])} judgements, {n_err} judge_error; scores hidden until the human scores exist")
        return 0
    try:
        a = analyze(read_sheet(), json.loads(QWEN_FILE.read_text(encoding="utf-8")) if QWEN_FILE.exists() else {},
                    factcheck(), force=args.force)
    except PermissionError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    ANALYSIS_FILE.write_text(to_markdown(a), encoding="utf-8", newline="\n")
    (EVAL / "judge_analysis.json").write_text(json.dumps(a, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(to_markdown(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
