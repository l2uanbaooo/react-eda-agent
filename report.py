"""Build the final EDA report of one dataset from the output of an agent run (GD7).

Usage (from the project root):
    .venv\\Scripts\\python.exe report.py --run abl-full-v1                 # every dataset of the run
    .venv\\Scripts\\python.exe report.py --run abl-full-v1 --dataset synthetic/sales.csv

Fixed template (SPEC section 7, Vietnamese headings). Two sources, labelled in the HTML:
* (tự động): computed here, deterministically, from the raw file (shape, types,
  missing values, duplicates, statistics, correlations, two simple charts);
* (agent): the agent's own results for the tasks on this dataset (question,
  value of `answer`, its FINAL text quoted verbatim, its Plotly figures).
No LLM is called and no ground truth is used: the report never says whether an
agent answer is correct.

Outputs in runs/_reports/<run_id>/<dataset>/:
* report.html       interactive, opens offline (plotly.js embedded once)
* report_judge.md   input for the report judges (eval/judge_rubric.md): no
                    appendix, no system/model names, no source labels, every
                    chart replaced by a text CHART card
* report.json       what went into the report
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import load_config  # noqa: E402
from data import DataLoadError, _looks_like_dates, list_sheets, load_data  # noqa: E402

TASKS_FILE = ROOT / "eval" / "tasks.json"
SECTIONS = ["1. Tổng quan dataset", "2. Cấu trúc và kiểu dữ liệu", "3. Chất lượng dữ liệu",
            "4. Thống kê mô tả và so sánh nhóm", "5. Quan hệ giữa các biến", "6. Biểu đồ",
            "7. Kết luận và khuyến nghị", "8. Phụ lục"]
GROUP_SECTION = {"G1": 1, "G4": 2, "G2": 3, "G3": 4, "G5": 5, "G6": 6}   # task group -> section index
CAUSAL_NOTE = ("Tương quan không phải là nhân quả: các hệ số ở đây chỉ cho biết hai biến cùng biến thiên "
               "mạnh hay yếu, không chứng minh biến này gây ra biến kia.")
RAW_NOTE = "Các số liệu (tự động) trong mục này tính trên dữ liệu gốc, chưa làm sạch."
MAX_TABLE_ROWS, SMALL_SHEET_ROWS = 40, 30


# ----------------------------------------------------------------------------
# Document model: sections -> blocks; rendered to HTML and to the judge text
# ----------------------------------------------------------------------------
def p(text, origin="auto"):
    return {"kind": "p", "text": text, "origin": origin}


def table(header, rows, caption="", origin="auto"):
    return {"kind": "table", "header": header, "rows": rows, "caption": caption, "origin": origin}


def bullets(items, origin="auto"):
    return {"kind": "list", "items": items, "origin": origin}


def chart(fig: dict, title: str, origin: str, task_id: str | None = None):
    return {"kind": "chart", "fig": fig, "title": title, "origin": origin, "task_id": task_id}


def finding(task: dict, res: dict | None):
    res = res or {}
    return {"kind": "finding", "origin": "agent", "task_id": task["id"], "question": task["question"],
            "has_answer": bool(res.get("status") == "final" and res.get("answer_found")),
            "answer": res.get("answer"), "final_text": res.get("final_text") or "",
            "status": res.get("status", "not run")}


# ----------------------------------------------------------------------------
# Deterministic analysis of the raw file
# ----------------------------------------------------------------------------
def _num(v, digits: int = 4, limit: int = 40) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if abs(f) >= 10 ** digits and abs(f) < 1e15:        # counts and big values: no scientific notation
            return f"{f:.0f}"
        return f"{f:.{digits}g}"
    s = str(v)
    return s if len(s) <= limit else s[:limit - 3] + "..."


def load_frames(path: Path) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """{label: DataFrame}: every sheet of a workbook, otherwise the single table."""
    sheets = list_sheets(path)
    if sheets:
        return {s["name"]: load_data(path, sheet=s["name"]) for s in sheets}, sheets
    return {path.name: load_data(path)}, []


def _numeric_text_share(s: pd.Series) -> float:
    vals = s.dropna()
    vals = vals[vals.map(lambda v: isinstance(v, str))]
    if len(vals) < 5:
        return 0.0
    cleaned = vals.str.replace(",", ".", regex=False).str.strip()
    return float(pd.to_numeric(cleaned, errors="coerce").notna().mean())


def column_info(df: pd.DataFrame) -> list[dict]:
    out, n = [], len(df)
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        try:
            nun = int(s.nunique(dropna=True))
        except TypeError:                 # unhashable cells (lists from JSON)
            nun = -1
        notes = []
        if s.dtype == object:
            types = {type(v).__name__ for v in s.dropna()}
            if len(types) > 1:
                notes.append("nhiều kiểu giá trị: " + ", ".join(sorted(types)))
            if _looks_like_dates(s):
                notes.append("text có dạng ngày")
            elif _numeric_text_share(s) >= 0.8:
                notes.append("số lưu dạng text")
            texts = s.dropna()[s.dropna().map(lambda v: isinstance(v, str))]
            if 0 < texts.nunique() <= 50 and texts.str.strip().str.lower().nunique() < texts.nunique():
                notes.append("cách viết không thống nhất (hoa/thường, khoảng trắng)")
        if nun == n and n > 0:
            notes.append("mọi giá trị khác nhau (giống mã định danh)")
        ex = ", ".join(_num(v) for v in s.dropna().unique()[:3]) if nun >= 0 else ""
        out.append({"column": str(c), "dtype": str(s.dtype), "missing": miss,
                    "missing_pct": round(100 * miss / n, 1) if n else 0.0, "unique": nun,
                    "examples": ex, "notes": notes})
    return out


def duplicate_rows(df: pd.DataFrame) -> int | None:
    try:
        return int(df.duplicated().sum())
    except TypeError:                     # unhashable cells (lists from JSON)
        return None


def numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include="number")
    return num.loc[:, num.nunique() > 1]


def iqr_outliers(df: pd.DataFrame) -> list[tuple[str, int, float, float, float, float]]:
    """(column, n outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR], low fence, high fence, min, max) for columns with outliers."""
    out = []
    for c, s in numeric_frame(df).items():
        s = s.dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = int(((s < lo) | (s > hi)).sum())
        if n:
            out.append((str(c), n, float(lo), float(hi), float(s.min()), float(s.max())))
    return out


def top_correlations(df: pd.DataFrame, k: int = 5) -> list[tuple[str, str, float, int]]:
    num = numeric_frame(df)
    if num.shape[1] < 2:
        return []
    corr = num.corr(method="pearson")
    cols = list(corr.columns)
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r):
                pairs.append((str(a), str(b), float(r), int(num[[a, b]].dropna().shape[0])))
    return sorted(pairs, key=lambda x: -abs(x[2]))[:k]


def missing_chart(label: str, info: list[dict]) -> dict | None:
    cols = [i for i in info if i["missing"] > 0]
    if not cols:
        return None
    return {"data": [{"type": "bar", "x": [i["column"] for i in cols], "y": [i["missing"] for i in cols],
                      "name": "giá trị thiếu"}],
            "layout": {"title": {"text": f"Số giá trị thiếu theo cột ({label})"},
                       "xaxis": {"title": {"text": "Cột"}}, "yaxis": {"title": {"text": "Số giá trị thiếu"}}}}


def corr_chart(label: str, df: pd.DataFrame) -> dict | None:
    num = numeric_frame(df)
    if num.shape[1] < 2:
        return None
    corr = num.corr(method="pearson").round(3)
    return {"data": [{"type": "heatmap", "z": corr.values.tolist(), "x": [str(c) for c in corr.columns],
                      "y": [str(c) for c in corr.index], "zmin": -1, "zmax": 1, "colorscale": "RdBu",
                      "name": "Pearson r"}],
            "layout": {"title": {"text": f"Ma trận tương quan Pearson giữa các cột số ({label})"},
                       "xaxis": {"title": {"text": "Cột"}}, "yaxis": {"title": {"text": "Cột"}}}}


# ----------------------------------------------------------------------------
# Agent side
# ----------------------------------------------------------------------------
def load_run(run_dir: Path) -> tuple[dict, dict[str, dict]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    results = {}
    for f in sorted((run_dir / "results").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        results[r["task_id"]] = r
    return manifest, results


def agent_figures(run_dir: Path, task_id: str) -> list[tuple[str, dict]]:
    d = run_dir / "outputs" / task_id
    if not d.is_dir():
        return []
    return [(f.stem, json.loads(f.read_text(encoding="utf-8"))) for f in sorted(d.glob("*.json"))]


def _fig_title(fig: dict, default: str) -> str:
    t = (fig.get("layout") or {}).get("title")
    t = t.get("text") if isinstance(t, dict) else t
    return str(t) if t else default


def _answered(res: dict | None) -> bool:
    return bool(res and res.get("status") == "final" and res.get("answer_found"))


# ----------------------------------------------------------------------------
# Building the document
# ----------------------------------------------------------------------------
def _deterministic_sections(sec: list[list[dict]], frames: dict, sheets: list[dict]) -> dict[str, list[dict]]:
    infos = {}
    for label, df in frames.items():
        info = infos[label] = column_info(df)
        cap = label if sheets else ""
        sec[1].append(table(["Cột", "Kiểu", "Thiếu", "Số giá trị khác nhau", "Ví dụ", "Ghi chú"],
                            [[i["column"], i["dtype"], f"{i['missing']} ({i['missing_pct']}%)",
                              str(i["unique"]) if i["unique"] >= 0 else "", i["examples"], "; ".join(i["notes"])]
                             for i in info][:MAX_TABLE_ROWS], caption=cap))
        if sheets and len(df) <= SMALL_SHEET_ROWS and df.shape[1] <= 6:
            sec[1].append(table([str(c) for c in df.columns],
                                [[_num(v, limit=300) for v in r] for r in df.itertuples(index=False)],
                                caption=f"Nội dung sheet {label} (sheet nhỏ, hiển thị đầy đủ)"))
        # 3. quality
        dup = duplicate_rows(df)
        miss = [i for i in info if i["missing"] > 0]
        dup_text = f"{dup} dòng trùng lặp hoàn toàn" if dup is not None else "không kiểm tra được dòng trùng (ô chứa list)"
        sec[2].append(p(f"{label + ': ' if sheets else ''}{len(df)} dòng; {dup_text}; "
                        f"{len(miss)}/{len(info)} cột có giá trị thiếu."))
        fmt_issue = [i for i in info if any(n.startswith(("text có", "số lưu", "nhiều kiểu", "cách viết"))
                                            for n in i["notes"])]
        rows = [[i["column"], f"{i['missing']} ({i['missing_pct']}%)",
                 "; ".join(n for n in i["notes"] if not n.startswith("mọi giá trị"))]
                for i in info if i["missing"] or i in fmt_issue]
        if rows:
            sec[2].append(table(["Cột", "Thiếu", "Vấn đề định dạng"], rows, caption=cap))
        # 4. statistics
        num = numeric_frame(df)
        if num.shape[1]:
            d = num.describe().T
            sec[3].append(table(["Cột", "n", "Trung bình", "Độ lệch chuẩn", "Min", "Trung vị", "Max"],
                                [[str(c), _num(r["count"]), _num(r["mean"]), _num(r["std"]), _num(r["min"]),
                                  _num(r["50%"]), _num(r["max"])] for c, r in d.iterrows()][:MAX_TABLE_ROWS],
                                caption=cap))
        cats = [i for i in info if i["dtype"] in ("object", "category", "bool")
                and 1 < i["unique"] <= 12 and i["unique"] < len(df)]
        for i in cats[:6]:
            vc = df[i["column"]].value_counts(dropna=True).head(5)
            sec[3].append(p(f"{label + ' / ' if sheets else ''}{i['column']}: "
                            + ", ".join(f"{_num(k)} = {int(v)}" for k, v in vc.items()) + " (5 giá trị nhiều nhất)."))
        # 5. relationships
        outl = iqr_outliers(df)
        if outl:
            sec[4].append(table(["Cột", "Số ngoại lệ", "Ngưỡng dưới", "Ngưỡng trên", "Min", "Max"],
                                [[c, str(n), _num(lo), _num(hi), _num(mn), _num(mx)] for c, n, lo, hi, mn, mx in outl],
                                caption=(label + ": " if sheets else "")
                                + "ngoại lệ theo quy tắc 1,5 x IQR (ngoài [Q1 - 1,5 IQR; Q3 + 1,5 IQR])"))
        pairs = top_correlations(df)
        if pairs:
            sec[4].append(table(["Cột A", "Cột B", "Pearson r", "Số dòng"],
                                [[a, b, f"{r:.3f}", str(n)] for a, b, r, n in pairs],
                                caption=(label + ": " if sheets else "") + "các cặp cột số có |r| lớn nhất"))
        for fig in (missing_chart(label, info), corr_chart(label, df)):
            if fig:
                sec[5].append(chart(fig, _fig_title(fig, ""), "auto"))
    return infos


def _recommendations(infos: dict, frames: dict, sheets: list[dict]) -> list[str]:
    recs = []
    for label, info in infos.items():
        pre = f"[{label}] " if sheets else ""
        for i in info:
            if i["missing"]:
                recs.append(f"{pre}Xử lý {i['missing']} giá trị thiếu ở cột {i['column']} ({i['missing_pct']}%) "
                            "trước khi tính thống kê trên cột này.")
            if "số lưu dạng text" in i["notes"]:
                recs.append(f"{pre}Chuyển cột {i['column']} sang kiểu số và đếm số giá trị không chuyển được.")
            if "text có dạng ngày" in i["notes"]:
                recs.append(f"{pre}Chuyển cột {i['column']} sang kiểu ngày, kiểm tra thứ tự ngày/tháng.")
            if any(n.startswith("cách viết") for n in i["notes"]):
                recs.append(f"{pre}Chuẩn hoá cách viết ở cột {i['column']} trước khi đếm theo nhóm.")
        dup = duplicate_rows(frames[label])
        if dup:
            recs.append(f"{pre}Loại {dup} dòng trùng lặp hoàn toàn trước khi tổng hợp.")
    return recs


def build_document(dataset: str, tasks: list[dict], run_dir: Path, datasets_dir: Path) -> dict:
    path = datasets_dir / dataset
    manifest, results = load_run(run_dir)
    sec: list[list[dict]] = [[] for _ in SECTIONS]
    try:
        frames, sheets = load_frames(path)
        load_error = None
    except DataLoadError as e:
        frames, sheets, load_error = {}, [], str(e)

    # 1. overview
    src = next(iter(frames.values())).attrs.get("source", {}) if frames else {}
    rows = [["Tệp", dataset], ["Định dạng", str(src.get("format", path.suffix.lstrip(".")))],
            ["Dung lượng", f"{path.stat().st_size:,} byte"]]
    if src.get("sep"):
        rows.append(["Đọc với", f"sep={src['sep']!r}, decimal={src['decimal']!r}, encoding={src['encoding']}"])
    for label, df in frames.items():
        rows.append([f"Kích thước ({label})" if sheets else "Kích thước", f"{len(df)} dòng x {df.shape[1]} cột"])
    sec[0].append(table(["Mục", "Giá trị"], rows))
    if sheets:
        sec[0].append(p(f"Tệp Excel có {len(sheets)} sheet: "
                        + ", ".join(f"{s['name']} ({s['rows']} dòng)" for s in sheets)
                        + ". Mọi sheet được mô tả ở mục 2."))
    if load_error:
        sec[0].append(p(f"Không đọc được tệp: {load_error}"))

    infos = _deterministic_sections(sec, frames, sheets)
    if frames:
        for i in (2, 3, 4):
            sec[i].insert(0, p(RAW_NOTE))
    sec[4].append(p(CAUSAL_NOTE))

    # agent findings, placed by task group
    for t in tasks:
        res = results.get(t["id"])
        if t["group"] == "G5":
            for name, fig in agent_figures(run_dir, t["id"]):
                sec[5].append(chart(fig, _fig_title(fig, name), "agent", t["id"]))
        sec[GROUP_SECTION[t["group"]]].append(finding(t, res))

    # 7. conclusions: agent results, rule-based recommendations, limits
    found = [b for s in sec[:7] for b in s if b["kind"] == "finding" and b["has_answer"]]
    plot_ids = {t["id"] for t in tasks if t["group"] == "G5"}
    missing_answers = [t["id"] for t in tasks if not _answered(results.get(t["id"]))]
    if found:
        sec[6].append(p("Các kết quả chính:", "agent"))
        sec[6].append(bullets([f"{b['question']} → " + (f"biểu đồ '{b['answer']}' (mục 6)" if b["task_id"] in plot_ids
                                                       else _answer_text(b["answer"], 200)) for b in found], "agent"))
    recs = _recommendations(infos, frames, sheets)
    if recs:
        sec[6].append(p("Khuyến nghị xử lý dữ liệu, rút ra từ mục 2–3:"))
        sec[6].append(bullets(recs[:10]))
    lim = ["Thống kê và tương quan (tự động) ở mục 4–5 tính trên dữ liệu gốc; các kết quả theo từng câu hỏi "
           "có thể đã tính sau khi làm sạch, nên hai loại số có thể khác nhau."]
    if missing_answers:
        lim.append(f"{len(missing_answers)} câu hỏi không có kết quả: {', '.join(missing_answers)}.")
    sec[6].append(p("Giới hạn:"))
    sec[6].append(bullets(lim))

    # 8. appendix
    exp = manifest.get("experiment", {})
    sb = manifest.get("sandbox")
    sb = sb.get("kind", sb.get("name", "")) if isinstance(sb, dict) else (sb or "")
    sec[7].append(p(f"Run {run_dir.name}; model {manifest.get('model') or exp.get('model', '')}; sandbox {sb}; "
                    f"temperature {exp.get('temperature')}; seed {exp.get('seed')}; profiling {exp.get('profiling')}; "
                    f"reflexion {exp.get('reflexion')}; commit {((manifest.get('git') or {}).get('commit') or '')[:7]}."))
    sec[7].append(table(["Task", "Trạng thái", "Số bước", "Lần chạy code", "Lỗi thực thi", "Lặp code", "Thời gian (s)"],
                        [[t["id"], str(r.get("status")), str(r.get("steps")), str(r.get("n_exec")),
                          str(r.get("n_exec_errors")), str(r.get("n_repeated_code", 0)), _num(r.get("duration_s"))]
                         for t in tasks if (r := results.get(t["id"]))]))
    return {"dataset": dataset, "run_id": run_dir.name, "tasks": [t["id"] for t in tasks], "sections": sec,
            "missing_answers": missing_answers}


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def _answer_text(v, limit: int = 600) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit] + " ..."


def _axis_title(lay: dict, name: str) -> str:
    t = (lay.get(name) or {}).get("title")
    return (t.get("text") if isinstance(t, dict) else t) or "(không có)"


def chart_card(fig: dict, title: str) -> str:
    lay = fig.get("layout") or {}
    series = []
    for tr in fig.get("data") or []:
        pts = tr.get("x") or tr.get("y") or tr.get("values") or tr.get("z") or []
        n = len(pts) if isinstance(pts, list) else (pts.get("shape", "?") if isinstance(pts, dict) else "?")
        warn = (" (CẢNH BÁO: cột cho từng dòng dữ liệu, không phải đại lượng đã gộp nhóm; trục y không phải tỉ lệ hay tổng)"
                if tr.get("type") == "bar" and isinstance(n, int) and n > 50 else "")
        series.append(f"{tr.get('name') or '(không tên)'} [{tr.get('type', 'scatter')}, {n} điểm]{warn}")
    types = sorted({str(tr.get("type", "scatter")) for tr in fig.get("data") or []})
    return (f"CHART: loại={', '.join(types) or '?'}; tiêu đề={title or '(không có)'}; "
            f"trục x={_axis_title(lay, 'xaxis')}; trục y={_axis_title(lay, 'yaxis')}; "
            f"series ({len(series)}): {'; '.join(series[:10])}")


_ORIGIN = {"auto": "tự động", "agent": "agent"}


def _html_block(b: dict, counter: list[int]) -> str:
    e = html.escape
    tag = "" if b["origin"] == "meta" else f' <span class="src">({_ORIGIN[b["origin"]]})</span>'
    if b["kind"] == "p":
        return f"<p>{e(b['text'])}{tag}</p>"
    if b["kind"] == "list":
        return "<ul>" + "".join(f"<li>{e(x)}</li>" for x in b["items"]) + "</ul>"
    if b["kind"] == "table":
        head = "".join(f"<th>{e(h)}</th>" for h in b["header"])
        body = "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in b["rows"])
        return f"<table><caption>{e(b['caption'])}{tag}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    if b["kind"] == "finding":
        ans = (f"<pre>{e(_answer_text(b['answer']))}</pre>" if b["has_answer"]
               else f"<p><b>Không có kết quả</b> (trạng thái: {e(str(b['status']))}).</p>")
        ft = (f"<p>Diễn giải của agent (nguyên văn, tiếng Anh):</p><blockquote>{e(b['final_text'])}</blockquote>"
              if b["final_text"] else "")
        return (f"<div class='finding'><p><b>Câu hỏi ({e(b['task_id'])}):</b> {e(b['question'])}{tag}</p>"
                f"<p>Kết quả (biến <code>answer</code>):</p>{ans}{ft}</div>")
    if b["kind"] == "chart":
        import plotly.io as pio
        counter[0] += 1
        fig = pio.from_json(json.dumps(b["fig"]), skip_invalid=True)
        div = fig.to_html(full_html=False, include_plotlyjs=False, div_id=f"fig{counter[0]}")
        who = f"agent, {b['task_id']}" if b["origin"] == "agent" else "tự động"
        return f"<figure>{div}<figcaption>{e(b['title'])} <span class='src'>({e(who)})</span></figcaption></figure>"
    raise ValueError(b["kind"])


CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}
h1{font-size:1.6em}h2{border-bottom:1px solid #ccc;padding-bottom:4px;margin-top:32px}
table{border-collapse:collapse;margin:8px 0 16px;font-size:.9em}th,td{border:1px solid #ccc;padding:3px 8px;text-align:left}
caption{text-align:left;font-weight:600;padding:4px 0}.src{color:#888;font-size:.85em;font-weight:normal}
.finding{border-left:3px solid #4a7;padding:2px 12px;margin:12px 0}pre{white-space:pre-wrap;background:#f6f6f6;padding:6px}
blockquote{margin:4px 0 4px 12px;color:#444;font-style:italic}figure{margin:16px 0}
mark.chk{background:#fff1a8;border-bottom:1px dashed #b8860b;padding:0 1px;color:inherit}"""


def render_html(doc: dict) -> str:
    from plotly.offline import get_plotlyjs
    counter = [0]
    body = "".join(f"<h2>{html.escape(t)}</h2>"
                   + ("".join(_html_block(b, counter) for b in blocks) or "<p>(không có nội dung)</p>")
                   for t, blocks in zip(SECTIONS, doc["sections"]))
    js = f"<script type='text/javascript'>{get_plotlyjs()}</script>" if counter[0] else ""
    return (f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'>"
            f"<title>Báo cáo EDA: {html.escape(doc['dataset'])}</title><style>{CSS}</style>{js}</head><body>"
            f"<h1>Báo cáo phân tích khám phá dữ liệu: {html.escape(doc['dataset'])}</h1>"
            f"<p class='src'>Tạo lúc {datetime.now().isoformat(timespec='seconds')} từ run {html.escape(doc['run_id'])}. "
            "(tự động) = tính trực tiếp từ tệp dữ liệu; (agent) = kết quả của agent.</p>" + body + "</body></html>")


def _md_block(b: dict) -> str:
    if b["kind"] == "p":
        return b["text"]
    if b["kind"] == "list":
        return "\n".join(f"- {x}" for x in b["items"])
    if b["kind"] == "table":
        cap = f"*{b['caption']}*\n\n" if b["caption"] else ""
        rows = [b["header"], ["---"] * len(b["header"])] + b["rows"]
        return cap + "\n".join("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows)
    if b["kind"] == "finding":
        out = [f"**Câu hỏi:** {b['question']}",
               f"Kết quả: `{_answer_text(b['answer'])}`" if b["has_answer"] else "Kết quả: không có kết quả."]
        if b["final_text"]:
            out.append(f"Diễn giải (nguyên văn, tiếng Anh): {b['final_text']}")
        return "\n\n".join(out)
    if b["kind"] == "chart":
        return chart_card(b["fig"], b["title"])
    raise ValueError(b["kind"])


def render_judge_md(doc: dict) -> str:
    """Judge input: sections 1-7 only, no source labels, no system or model names."""
    out = [f"# Báo cáo phân tích khám phá dữ liệu: {Path(doc['dataset']).name}"]
    for title, blocks in zip(SECTIONS[:7], doc["sections"][:7]):
        out.append(f"## {title}")
        out += [_md_block(b) for b in blocks] or ["(không có nội dung)"]
    text = "\n\n".join(out) + "\n"
    return re.sub(r" ?\((?:tự động|agent)\)", "", text)


# ----------------------------------------------------------------------------
# Open mode: the agent wrote the report (open_mode.py); wrap it for the demo
# ----------------------------------------------------------------------------
_INLINE = [(re.compile(r"`([^`]+)`"), r"<code>\1</code>"), (re.compile(r"\*\*([^*]+)\*\*"), r"<b>\1</b>"),
           (re.compile(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])"), r"<i>\1</i>")]


def _inline(text: str) -> str:
    s = html.escape(text, quote=False)
    for rx, rep in _INLINE:
        s = rx.sub(rep, s)
    return s


def md_to_html(md: str) -> str:
    """Minimal Markdown (headings, paragraphs, lists, pipe tables, bold, italic, code)."""
    out, para, lst, tbl = [], [], None, []

    def flush():
        nonlocal para, lst, tbl
        if para:
            out.append("<p>" + " ".join(_inline(x) for x in para) + "</p>")
        if lst:
            tag, items = lst
            out.append(f"<{tag}>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + f"</{tag}>")
        if tbl:
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in tbl
                    if not re.match(r"^\s*\|?\s*:?-{2,}", r)]
            head, body = rows[0], rows[1:]
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</tbody></table>")
        para, lst, tbl = [], None, []

    for line in md.splitlines():
        s = line.strip()
        h = re.match(r"^(#{1,6})\s+(.*)$", s)
        ul = re.match(r"^[-*+]\s+(.*)$", s)
        ol = re.match(r"^\d+[.)]\s+(.*)$", s)
        if not s:
            flush()
        elif h:
            flush()
            n = max(2, len(h.group(1)))                               # "## 1. ..." -> <h2>, like the appendix heading
            out.append(f"<h{n}>{_inline(h.group(2))}</h{n}>")
        elif s.startswith("|"):
            if para or lst:
                flush()
            tbl.append(s)
        elif ul or ol:
            tag = "ul" if ul else "ol"
            if para or tbl or (lst and lst[0] != tag):
                flush()
            lst = lst or (tag, [])
            lst[1].append((ul or ol).group(1))
        elif lst and line.startswith((" ", "\t")):
            lst[1][-1] += " " + s
        else:
            if lst or tbl:
                flush()
            para.append(s)
    flush()
    return "\n".join(out)


CHECK_TITLE = "Cần kiểm tra: không tìm thấy con số này trong output của code"


def _number_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, label) of every number token, found exactly as open_mode.grounding() finds them;
    the label carries a trailing % like the grounding's ungrounded_tokens."""
    from open_mode import NUMBER_RE, SCI_RE
    t = text.replace("−", "-")                                    # same length: offsets stay valid
    spans = [(m.start(), m.end(), m.group(0)) for m in SCI_RE.finditer(t)]
    masked = SCI_RE.sub(lambda m: " " * len(m.group(0)), t)
    for m in NUMBER_RE.finditer(masked):
        pct = masked[m.end():m.end() + 2].lstrip().startswith("%")
        spans.append((m.start(), m.end(), m.group(0) + ("%" if pct else "")))
    return sorted(spans)


def mark_ungrounded(body_html: str, tokens: list[str]) -> tuple[str, int]:
    """Highlight the ungrounded numbers in rendered agent text: text nodes only (never inside a tag or
    attribute) and never in headings, which the grounding check skips too. Returns (html, marks)."""
    want = set(tokens or [])
    if not want:
        return body_html, 0
    out, n, in_heading = [], 0, False
    for part in re.split(r"(<[^>]+>)", body_html):
        if part.startswith("<"):
            if re.match(r"<h[1-6][\s>]", part):
                in_heading = True
            elif re.match(r"</h[1-6]>", part):
                in_heading = False
            out.append(part)
            continue
        if in_heading or not part:
            out.append(part)
            continue
        pos, buf = 0, []
        for start, end, label in _number_spans(part):
            if label in want:
                if label.endswith("%"):                              # mark "12.5%" whole, not "12.5"
                    end = part.index("%", end) + 1
                buf.append(part[pos:start] + f"<mark class='chk' title='{CHECK_TITLE}'>{part[start:end]}</mark>")
                pos, n = end, n + 1
        out.append("".join(buf) + part[pos:])
    return "".join(out), n


def _split_before_section(md: str, n: int) -> tuple[str, str]:
    """(text before the '## n.' heading, rest); ('md', '') when the heading is missing."""
    m = re.search(rf"^##\s*{n}\.", md, re.M)
    return (md[:m.start()], md[m.start():]) if m else (md, "")


def open_judge_md(report_md: str, figures: list[tuple[str, dict]]) -> str:
    """Judge input: the agent's report text + one CHART card per saved figure (end of section 6)."""
    cards = "\n\n".join(chart_card(f, _fig_title(f, name)) for name, f in figures)
    if not cards:
        return report_md
    before7, rest = _split_before_section(report_md, 7)
    if not rest and not re.search(r"^##\s*6\.", report_md, re.M):
        return report_md.rstrip() + "\n\n" + cards + "\n"
    return before7.rstrip() + "\n\n" + cards + "\n\n" + rest


def build_open_report(run_dir: Path, name: str, dataset: str, datasets_dir: Path, out_root: Path) -> Path:
    run_dir = Path(run_dir)
    odir = run_dir / "open" / name
    res = json.loads((odir / "open_result.json").read_text(encoding="utf-8"))
    report_md = (odir / "report_agent.md").read_text(encoding="utf-8")
    figures = agent_figures(run_dir, name)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    out = Path(out_root) / run_dir.name / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report_judge.md").write_text(open_judge_md(report_md, figures), encoding="utf-8", newline="\n")

    counter = [0]
    figs_html = "".join(_html_block(chart(f, _fig_title(f, n), "agent", name), counter) for n, f in figures)
    before7, rest = _split_before_section(report_md, 7)
    g = res.get("grounding") or {}
    tokens = g.get("ungrounded_tokens") or []
    part1, n1 = mark_ungrounded(md_to_html(before7), tokens)
    part7, n7 = mark_ungrounded(md_to_html(rest), tokens)
    body = part1 + figs_html + part7
    if n1 + n7:
        cut = (" Danh sách được kiểm tra bị giới hạn nên có thể còn số chưa được tô; xem phụ lục."
               if (g.get("ungrounded") or 0) > len(tokens) else "")
        body = ("<p class='src'><mark class='chk'>Số được tô nền</mark>: không tìm thấy trong output của code "
                "(kiểm tra tự động, không dùng LLM), nên <b>cần kiểm tra</b>; như vậy không có nghĩa là sai. "
                f"Số không tô vẫn có thể bị gán sai nhóm hoặc sai ngữ cảnh.{cut}</p>" + body)
    if res.get("user_prompt"):
        body = (f"<div class='finding'><p><b>Yêu cầu của bạn:</b> {html.escape(res['user_prompt'])}</p></div>" + body)
    # appendix: how the report was made + the deterministic profile of the file (not given to the judges)
    p1, p2, g = res["phase1"], res["phase2"] or {}, res.get("grounding") or {}
    exp = manifest.get("experiment", {})
    meta = table(["Mục", "Giá trị"], [
        ["Run", f"{run_dir.name} (model {manifest.get('model')}, temperature {exp.get('temperature')}, seed {exp.get('seed')}, "
                f"profiling {exp.get('profiling')}, reflexion {exp.get('reflexion')}, commit "
                f"{((manifest.get('git') or {}).get('commit') or '')[:7]})"],
        ["Pha 1 (EDA, chạy code)", f"{p1['status']}; {p1['steps']}/{p1['max_steps']} bước; {p1['n_exec']} lần chạy code, "
                                   f"{p1['n_exec_errors']} lỗi; {_num(p1['duration_s'])} s"],
        ["Pha 2 (viết báo cáo)", (f"{PHASE2_NOTE_VI} {p2.get('completion_tokens')} token sinh ra; mục thiếu: "
                                  f"{p2.get('sections_missing') or 'không'}") if p2.get("status") == "ok" else
                                 "không chạy: pha 1 không kết thúc bằng FINAL nên không viết báo cáo"],
        ["open_guard_v2", (f"bật: {p1.get('n_final_refused', 0)} lần FINAL bị từ chối vì thiếu biểu đồ; "
                           + ("KHÔNG ĐẠT ngưỡng biểu đồ (hết số lần từ chối, FINAL được chấp nhận)"
                              if p1.get("guard_gave_up") else f"{p1.get('n_figures', '?')} biểu đồ đã lưu"))
                          if p1.get("open_guard_v2") else "tắt"],
        ["open_guard", (f"bật: {p1.get('n_final_refused', 0)} lần FINAL bị từ chối; {p1.get('n_exec_ok', '?')} bước code "
                        f"thành công, {p1.get('n_figures', '?')} biểu đồ; người viết báo cáo không nhận `answer`")
                       if p1.get("open_guard") else
                       ("lite: không chặn FINAL; người viết báo cáo không nhận `answer`; pha 1 không xong thì không viết báo cáo"
                        if p1.get("open_guard_lite") else "tắt")],
        ["Ký tự CJK trong báo cáo", f"{p2.get('cjk_chars', 0)}" + (f" ({p2.get('cjk_sample')})" if p2.get("cjk_flag") else "")],
        ["Kiểm tra con số (không dùng LLM; chỉ số thô)",
         (f"{g.get('ungrounded')}/{g.get('numbers')} con số không tìm thấy trong output của code: "
          f"{', '.join(g.get('ungrounded_tokens') or []) or '-'}") if g else "không áp dụng (không có báo cáo)"]], origin="meta")
    sec: list[list[dict]] = [[] for _ in SECTIONS]
    try:
        frames, sheets = load_frames(Path(datasets_dir) / dataset)
        _deterministic_sections(sec, frames, sheets)
    except DataLoadError as e:
        sec[0].append(p(f"Không đọc được tệp: {e}"))
    auto = "".join(f"<h4>{html.escape(SECTIONS[i])}</h4>"
                   + "".join(_html_block(b, counter) for b in sec[i] if b["kind"] != "chart")
                   for i in (1, 2, 3, 4) if sec[i])
    from plotly.offline import get_plotlyjs
    js = f"<script type='text/javascript'>{get_plotlyjs()}</script>" if counter[0] else ""
    page = (f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>Báo cáo EDA: {html.escape(dataset)}"
            f"</title><style>{CSS}</style>{js}</head><body>"
            f"<h1>Báo cáo phân tích khám phá dữ liệu: {html.escape(dataset)}</h1>"
            + ("<p class='src'>Mục 1–7 do agent viết (chế độ mở: agent chỉ nhận tệp dữ liệu). Biểu đồ do agent tạo. "
               "Mục 8 (phụ lục) gồm thông tin chạy và hồ sơ dữ liệu tính tự động, không phải do agent viết.</p>"
               if p2.get("status") == "ok" else
               "<p class='src'>Phân tích chưa hoàn tất, nên không có báo cáo do agent viết. Phụ lục bên dưới "
               "là thông tin chạy và hồ sơ dữ liệu tính tự động.</p>") +
            f"{body}<h2>{html.escape(SECTIONS[7])}</h2>{_html_block(meta, counter)}{auto}</body></html>")
    (out / "report.html").write_text(page, encoding="utf-8")
    info = {"dataset": dataset, "run_id": run_dir.name, "mode": "open", "n_charts": {"agent": len(figures)},
            "phase2": PHASE2_NOTE_VI if p2.get("status") == "ok" else p2.get("note"), "phase2_status": p2.get("status"),
            "open_guard": bool(p1.get("open_guard")), "open_guard_lite": bool(p1.get("open_guard_lite")),
            "cjk_chars": p2.get("cjk_chars", 0),
            "grounding": {k: g.get(k) for k in ("numbers", "ungrounded")}}
    (out / "report.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


PHASE2_NOTE_VI = "Pha 2 là MỘT lượt gọi LLM duy nhất, không thực thi code."


# ----------------------------------------------------------------------------
# Entry points
# ----------------------------------------------------------------------------
def tasks_by_dataset(tasks_file: Path = TASKS_FILE) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for t in json.loads(Path(tasks_file).read_text(encoding="utf-8"))["tasks"]:
        out.setdefault(t["file"], []).append(t)
    return out


def slug(dataset: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", dataset)


def build_report(dataset: str, run_dir: Path, out_root: Path, datasets_dir: Path,
                 tasks_file: Path = TASKS_FILE) -> Path:
    tasks = tasks_by_dataset(tasks_file)[dataset]
    doc = build_document(dataset, tasks, run_dir, datasets_dir)
    out = out_root / run_dir.name / slug(dataset)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.html").write_text(render_html(doc), encoding="utf-8")
    (out / "report_judge.md").write_text(render_judge_md(doc), encoding="utf-8", newline="\n")
    blocks = [b for s in doc["sections"] for b in s]
    meta = {"dataset": dataset, "run_id": run_dir.name, "tasks": doc["tasks"],
            "missing_answers": doc["missing_answers"],
            "n_charts": {o: sum(b["kind"] == "chart" and b["origin"] == o for b in blocks) for o in ("auto", "agent")},
            "n_findings": sum(b["kind"] == "finding" for b in blocks)}
    (out / "report.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the EDA report(s) of an agent run")
    ap.add_argument("--run", required=True, help="run id under runs/ (e.g. abl-full-v1)")
    ap.add_argument("--dataset", default=None, help="dataset path as in tasks.json; default: all")
    ap.add_argument("--out", default=None, help="default: runs/_reports")
    args = ap.parse_args(argv)
    cfg = load_config()
    run_dir = Path(cfg.runs_dir) / args.run
    out_root = Path(args.out) if args.out else Path(cfg.runs_dir) / "_reports"
    for ds in ([args.dataset] if args.dataset else list(tasks_by_dataset())):
        print(build_report(ds, run_dir, out_root, Path(cfg.datasets_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
