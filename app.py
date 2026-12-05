"""Streamlit demo (GD7): pick a data FOLDER (or upload a file) -> preview the data -> optionally write your own
analysis request -> open mode (the agent does the EDA and writes the report) -> the HTML report of report.py.

Run (from the project root):
    .venv\\Scripts\\streamlit.exe run app.py

The page only collects input and displays results; all work is done by analyze_file(), which calls exactly
open_mode.run_open() and report.build_open_report() (the functions used for the evaluated reports).
"""
from __future__ import annotations

import json
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chat  # noqa: E402
import notebook  # noqa: E402
from agent import TaskSpec, run_spec  # noqa: E402
import open_mode  # noqa: E402
import prompts as P  # noqa: E402
import report  # noqa: E402
from config import load_config  # noqa: E402
from data import FORMATS, DataLoadError, preview  # noqa: E402
from llm import is_thinking_model  # noqa: E402
from sandbox.docker_sandbox import image_exists  # noqa: E402

SUPPORTED = tuple(sorted(FORMATS))                 # one list of formats everywhere (data.FORMATS)
MAX_UPLOAD_MB = 50
MAX_FILES_LISTED = 300
MAX_LIST_DEPTH = 4
DEFAULT_FOLDER = ROOT / "demo_data"
PINNED_PANDAS = "2.2.3"          # requirements: pandas 3.x changes the string dtype
# Demo configuration, decided by the pre-registered criteria in eval/open_guard_registration.md:
# open_guard_lite met C1 and C3 on open-lite-s42 (eval/OPEN_FACTCHECK_lite_s42.md); open_guard stays OFF.
DEMO_OVERRIDES = {"open_guard_lite": True, "open_guard": False, "error_hint_v2": True,
                  "report_writer_v2": True, "open_guard_v2": True, "data_guard": True}
# Warning shown on every page. The share is measured for the evaluated model only
# (eval/OPEN_FACTCHECK_lite_s42.md: 7/43 claims wrong or fabricated); for any other model it is not measured.
EVALUATED_MODEL = "qwen2.5-coder:14b"
# App only (config.py defaults unchanged): Qwen3.x writes longer replies; at num_predict=1024 the code block was
# cut before its closing ``` and the step failed with format_error (hr.xlsx, qwen3.6:35b-a3b-coding); at 2048 the
# first reply on hr.xlsx was still cut (one all-in-one script of 2048 tokens).
# num_ctx grows by the same amount, so the room left for the phase-1 prompt stays (num_ctx - num_predict).
THINKING_NUM_PREDICT = 4096


def demo_warning(model: str) -> str:
    if model == EVALUATED_MODEL:
        return ("Báo cáo do model 14B viết; khoảng 16% khẳng định có thể sai, "
                "hãy kiểm tra số liệu trước khi dùng.")
    return (f"Báo cáo do model {model} viết. Tỉ lệ khẳng định sai của model này chưa đo "
            "(con số khoảng 16% chỉ đo trên qwen2.5-coder:14b); hãy kiểm tra số liệu trước khi dùng.")


def token_limits(cfg, model: str) -> dict:
    """num_predict / num_ctx for one model in the app. Unchanged for every model except Qwen3.x and similar."""
    if not is_thinking_model(model) or cfg.num_predict >= THINKING_NUM_PREDICT:
        return {"num_predict": cfg.num_predict, "num_ctx": cfg.num_ctx}
    extra = THINKING_NUM_PREDICT - cfg.num_predict
    return {"num_predict": THINKING_NUM_PREDICT, "num_ctx": cfg.num_ctx + extra}


# Demo sandbox image = the evaluated eda-sandbox:1.1 + statsmodels (sandbox/Dockerfile.demo). Used only if built;
# otherwise the app keeps cfg.docker_image. config.py (and so every eval run) still uses 1.1.
DEMO_IMAGE = "eda-sandbox:1.1-stats"


def sandbox_image(cfg, exists=None) -> str:
    if cfg.sandbox_mode != "docker":
        return cfg.docker_image
    exists = exists or image_exists
    return DEMO_IMAGE if exists(DEMO_IMAGE) else cfg.docker_image


SKIP_DIRS = {"__pycache__", "node_modules", ".git", ".venv", "venv"}
# Models offered in the sidebar. The first is the model of every evaluated run; the others must be pulled on the
# Kaggle server first (kaggle/ollama_kaggle.ipynb, AGENT_MODEL). Qwen3.x run with "thinking" off (llm.py).
MODEL_CHOICES = ["qwen2.5-coder:14b", "qwen3.6:35b-a3b-coding", "qwen3.6:35b-a3b", "qwen3.6:27b", "qwen3.5:9b"]
OTHER_MODEL = "(nhập tên khác)"


class UploadError(ValueError):
    """Message meant for the person using the demo."""


def normalize_url(text: str | None) -> str | None:
    """URL typed in the sidebar -> 'https://host' (no trailing slash, no /api path), or None if unusable."""
    url = (text or "").strip().strip('"').strip("'").rstrip("/")
    url = re.sub(r"/api(/.*)?$", "", url)
    if not re.match(r"^https?://[^\s/]+$", url):
        return None
    return url


def safe_filename(name: str) -> str:
    """Keep only the base name and a conservative character set (no path traversal)."""
    base = Path(str(name).replace("\\", "/")).name
    stem, suffix = Path(base).stem, Path(base).suffix.lower()
    if suffix not in SUPPORTED:
        raise UploadError(f"Định dạng {suffix or '(không có)'} chưa được hỗ trợ; dùng {', '.join(SUPPORTED)}.")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "data"
    return f"{stem[:60]}{suffix}"


def save_upload(name: str, data: bytes, upload_root: Path) -> tuple[Path, str]:
    """Write the upload into its own new folder; that folder becomes the sandbox's /data (read-only)."""
    if not data:
        raise UploadError("Tệp rỗng.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"Tệp lớn hơn {MAX_UPLOAD_MB} MB.")
    fname = safe_filename(name)
    folder = Path(upload_root) / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / fname).write_bytes(data)
    return folder, fname


# ----------------------------------------------------------------------------
# Folder import
# ----------------------------------------------------------------------------
def list_data_files(folder: str | Path) -> tuple[Path, list[dict]]:
    """(resolved folder, readable data files found below it): relative path, format, size. Looks at most
    MAX_LIST_DEPTH levels deep and lists at most MAX_FILES_LISTED files; skips hidden and tool folders."""
    text = str(folder or "").strip().strip('"')
    if not text:
        raise UploadError("Hãy nhập đường dẫn thư mục dữ liệu.")
    root = Path(text).expanduser()
    if not root.is_dir():
        raise UploadError(f"Không tìm thấy thư mục: {root}")
    root = root.resolve()
    files = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if (not p.is_file() or p.suffix.lower() not in FORMATS or len(rel.parts) > MAX_LIST_DEPTH
                or any(part.startswith(".") or part in SKIP_DIRS for part in rel.parts)):
            continue
        files.append({"rel": rel.as_posix(), "format": FORMATS[p.suffix.lower()],
                      "size_kb": round(p.stat().st_size / 1024, 1)})
        if len(files) >= MAX_FILES_LISTED:
            break
    return root, files


def analyze_file(folder: Path, rel: str, cfg, llm, user_prompt: str | None = None, on_event=None,
                 other_rels: list[str] | None = None) -> dict:
    """One data file (relative to `folder`, which the sandbox mounts read-only as /data) -> open mode -> HTML report."""
    cfg = cfg.replace(**DEMO_OVERRIDES)
    runs = Path(cfg.runs_dir)
    ucfg = cfg.replace(datasets_dir=str(folder))
    run_dir = runs / f"app-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    open_mode.prepare_manifest(run_dir, ucfg)
    res = open_mode.run_open(ucfg, llm, rel, run_dir, user_prompt=user_prompt, on_event=on_event, other_rels=other_rels)
    out = {"result": res, "file": rel, "html_path": None, "report_md_path": None, "error": None,
           "data_dir": folder, "log_path": run_dir / res["log"] if res.get("log") else None}
    p2 = res.get("phase2") or {}
    if p2.get("status") in ("ok", "incomplete"):          # "incomplete" (open_guard): a notice, not a report
        rep_dir = report.build_open_report(run_dir, res["name"], rel, folder, runs / "_reports")
        out["html_path"] = rep_dir / "report.html"
        out["report_md_path"] = run_dir / "open" / res["name"] / "report_agent.md"
    else:
        out["error"] = p2.get("error") or p2.get("skipped") or "không viết được báo cáo"
    out["out_dir"] = run_dir / res["outputs"] if res.get("outputs") else None
    return out


# ----------------------------------------------------------------------------
# Quick question: the evaluated agent loop as is (agent.run_spec, the path of `agent.py --file --question`)
# ----------------------------------------------------------------------------
QUICK_ANSWER_FORMAT = "a JSON-compatible value"    # the agent CLI's default --answer-format
MAX_QUESTION = 1000


def ask_question(folder: Path, rel: str, cfg, llm, question: str, on_event=None,
                 other_rels: list[str] | None = None) -> dict:
    """One question on one file -> short answer computed by code. No DEMO_OVERRIDES and no report writer:
    the configuration is the evaluated one (plus model / token limits / image chosen in the sidebar)."""
    question = (question or "").strip()[:MAX_QUESTION]
    if not question:
        raise UploadError("Hãy nhập câu hỏi.")
    run_dir = Path(cfg.runs_dir) / f"ask-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    ucfg = cfg.replace(datasets_dir=str(folder))
    open_mode.prepare_manifest(run_dir, ucfg)
    extra = P.multi_file_text(open_mode.other_files(ucfg, folder, other_rels))      # "" unless cfg.multi_file
    spec = TaskSpec(open_mode.slug(rel), question, rel, QUICK_ANSWER_FORMAT, extra)
    res, log_path, out_dir = run_spec(ucfg, llm, spec, run_dir, on_event=on_event)
    return {"question": question, "file": rel, "data_dir": folder, "run_dir": run_dir, "log_path": log_path,
            "out_dir": out_dir, "status": res.status, "answer_found": res.answer_found, "answer": res.answer,
            "final_text": res.final_text, "steps": res.steps, "max_steps": ucfg.max_steps, "n_exec": res.n_exec,
            "n_exec_errors": res.n_exec_errors, "duration_s": res.duration_s, "error": res.error}


# ----------------------------------------------------------------------------
# Files the agent wrote to /output (charts from save_fig, exported tables, ...)
# ----------------------------------------------------------------------------
MAX_DOWNLOAD_MB = 50
MIME = {".csv": "text/csv", ".tsv": "text/tab-separated-values", ".txt": "text/plain", ".md": "text/markdown",
        ".html": "text/html", ".json": "application/json", ".png": "image/png", ".svg": "image/svg+xml",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".parquet": "application/octet-stream"}


def output_files(out_dir) -> list[Path]:
    """Regular files under out_dir (no links, nothing outside it, at most MAX_DOWNLOAD_MB each).
    A chart saved by save_fig is offered once, as its .html; its .json twin is skipped."""
    if not out_dir or not Path(out_dir).is_dir():
        return []
    base = Path(out_dir).resolve()
    files = []
    for p in sorted(Path(out_dir).rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            p.resolve().relative_to(base)
        except ValueError:
            continue
        if p.stat().st_size <= MAX_DOWNLOAD_MB * 1024 * 1024:
            files.append(p)
    html = {p.with_suffix("") for p in files if p.suffix.lower() == ".html"}
    return [p for p in files if not (p.suffix.lower() == ".json" and p.with_suffix("") in html)]


def show_outputs(st, out_dir, key: str) -> None:
    files = output_files(out_dir)
    if not files:
        return
    with st.expander(f"File agent đã tạo ({len(files)}): biểu đồ (.html) và dữ liệu xuất ra", expanded=False):
        for i, p in enumerate(files):
            rel = p.relative_to(out_dir).as_posix()
            st.download_button(f"Tải {rel} ({p.stat().st_size / 1024:.1f} KB)", p.read_bytes(), file_name=p.name,
                               mime=MIME.get(p.suffix.lower(), "application/octet-stream"), key=f"dl_out_{key}_{i}")


def answer_table(answer) -> list[dict] | None:
    """Rows to show as a table: a list of records, or a flat dict of scalars; None = show as JSON."""
    scalar = (str, int, float, bool, type(None))
    if (isinstance(answer, list) and answer and all(isinstance(r, dict) for r in answer)
            and all(isinstance(v, scalar) for r in answer for v in r.values())):
        return answer
    if isinstance(answer, dict) and len(answer) > 1 and all(isinstance(v, scalar) for v in answer.values()):
        return [{"mục": str(k), "giá trị": v} for k, v in answer.items()]
    return None


def show_answer(st, out: dict, key: str) -> None:
    st.markdown(f"**Hỏi** ({out['file']}): {out['question']}")
    if out["status"] == "final" and out["answer_found"]:
        st.success("Trả lời (giá trị `answer` do code tính):")
        rows = answer_table(out["answer"])
        if rows is not None:
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.code(json.dumps(out["answer"], ensure_ascii=False, indent=1, default=str), language="json")
    elif out["status"] == "final":
        st.warning("Agent kết thúc nhưng không đặt biến `answer`; chỉ có lời giải thích bên dưới.")
    else:
        st.error(f"Chưa trả lời được (trạng thái {out['status']}" + (f": {out['error']}" if out["error"] else "") + ").")
    if out["final_text"]:
        st.markdown(f"> {out['final_text']}")
    st.caption(f"{out['steps']}/{out['max_steps']} bước, {out['n_exec']} lần chạy code ({out['n_exec_errors']} lỗi), "
               f"{out['duration_s']:.0f}s. Kiểm tra code bên dưới trước khi dùng con số.")
    show_code(st, out, key)
    show_outputs(st, out.get("out_dir"), key)
    st.button("Hỏi tiếp trong Trò chuyện", key=f"go_chat_{key}", on_click=go_chat, args=(st.session_state,),
              help="Mở chế độ Trò chuyện trên file này; câu đầu kèm kết quả này làm ngữ cảnh.")


def progress_line(rec: dict, elapsed_s: float) -> str | None:
    """One line of live progress for a log record (None = nothing to show)."""
    el = f"Đã chạy {elapsed_s:.0f}s"
    ev = rec.get("event")
    if ev == "phase2_start":
        return f"Pha 2: đang viết báo cáo (một lượt gọi LLM). {el}"
    if ev == "time_budget":
        return f"Hết thời gian cho phép: dừng pha 1. {el}"
    if ev != "step" or not rec.get("llm"):
        return None
    x = rec["llm"]
    tok = x.get("completion_tokens") or 0
    sec = x.get("eval_s") or x.get("duration_s") or 0
    speed = f", {tok / sec:.1f} token/s" if tok and sec else ""
    ex = rec.get("exec") or {}
    what = {"code": "chạy code", "final": "kết thúc phân tích", "invalid": "trả lời sai định dạng"}.get(
        rec.get("kind"), str(rec.get("kind")))
    if rec.get("final_refused"):
        what = "FINAL bị từ chối (chưa đủ biểu đồ)"
    elif ex.get("ok") is False:
        what = "chạy code: lỗi" + (" (quá thời gian)" if ex.get("timed_out") else "")
    elif ex.get("data_warnings"):
        what += f" (cảnh báo: {len(ex['data_warnings'])} cột bị hỏng khi đổi kiểu)"
    code_s = f", code {ex['duration_s']:.1f}s" if ex.get("duration_s") is not None else ""
    return f"Pha 1, bước {rec.get('step')}: {what}. LLM {x.get('duration_s') or 0:.1f}s, {tok} token{speed}{code_s}. {el}"


def timing_rows(t: dict) -> list[dict]:
    """The timing table shown after a run (result['timing'] from open_mode.timing_summary)."""
    a, b = t.get("phase1") or {}, t.get("phase2") or {}
    return [
        {"Phần": "Pha 1: LLM", "Giây": a.get("llm_s"), "Token sinh": a.get("completion_tokens"),
         "Token/s": a.get("gen_tok_s"), "Ghi chú": f"{a.get('llm_calls', 0)} lượt gọi; đọc prompt "
                                                   f"{a.get('prompt_tokens', 0)} token ({a.get('prompt_tok_s') or '-'} token/s)"},
        {"Phần": "Pha 1: chạy code", "Giây": a.get("code_s"), "Token sinh": None, "Token/s": None,
         "Ghi chú": f"{a.get('code_timeouts', 0)} bước quá thời gian"},
        {"Phần": "Pha 2: viết báo cáo", "Giây": b.get("llm_s"), "Token sinh": b.get("completion_tokens"),
         "Token/s": b.get("gen_tok_s"), "Ghi chú": "một lượt gọi LLM"},
        {"Phần": "Tổng", "Giây": t.get("total_s"), "Token sinh": None, "Token/s": None,
         "Ghi chú": f"tốc độ đo bởi: {a.get('speed_source', '-')}"},
    ]


_DATE_NAME = re.compile(r"date|time|month|year|period|^ts$|ngay|ngày|tháng|thang|năm|thời gian", re.I)
_ID_NAME = re.compile(r"(^|_|\b)(id|code|ma|mã|stt|index|key|zip|phone)($|_|\b)", re.I)
_GEO_NAME = re.compile(r"^(lat|lon|lng|latitude|longitude|x|y)$", re.I)
_MEASURES = ("revenue", "doanh", "sales", "profit", "amount", "value", "price", "giá", "salary", "lương", "income",
             "spent", "charges", "cost", "total", "bill", "survived", "target", "score", "tip", "quantity", "units", "count")
_MEASURE_NAME = re.compile("|".join(_MEASURES), re.I)
_DATE_TEXT = re.compile(r"^\d{1,4}[./-]\d{1,2}[./-]\d{1,4}")


def _measure_rank(name: str) -> int:
    low = name.lower()
    return next((i for i, k in enumerate(_MEASURES) if k in low), len(_MEASURES))
_NUMBER_TEXT = re.compile(r"^-?[\d.,\s]+$")


def _looks_like_date(text: str) -> bool:
    import pandas as pd
    if _DATE_TEXT.match(text):
        return True                                          # 01.01.2024, 2024-01-05, 5/1/24
    if not text or _NUMBER_TEXT.match(text) or not re.search(r"\d", text):
        return False                                         # "Sun", "Thu" or plain numbers are not dates
    try:
        pd.to_datetime(text)
        return True
    except (ValueError, TypeError, OverflowError):
        return False


def _main_sheet(pv: dict | None) -> dict | None:
    ok = [s for s in (pv or {}).get("sheets", []) if not s.get("error") and s.get("columns")]
    return max(ok, key=lambda s: int(s["shape"][0]) * len(s["columns"]), default=None)  # skip README/dictionary sheets


def suggest_prompt(pv: dict | None) -> str:
    """Analysis request suggested from a data preview (deterministic, no LLM): the user can edit it."""
    sheet = _main_sheet(pv)
    if sheet is None:
        return ""
    n_rows = max(int(sheet["shape"][0]), 1)
    dates, nums, cats, num_text = [], [], [], []
    for c in sheet["columns"]:
        name, dtype, uniq, ex = str(c["name"]), str(c["dtype"]).lower(), c.get("unique"), str(c.get("example") or "")
        numeric = dtype.startswith(("int", "float", "uint"))
        if "datetime" in dtype or (dtype == "object" and _DATE_NAME.search(name) and _looks_like_date(ex)):
            dates.append(name)
        elif _ID_NAME.search(name) or (uniq == n_rows and n_rows > 20 and not dtype.startswith("float")):
            continue                                         # identifiers are neither measures nor groups
        elif numeric and uniq is not None and uniq <= 10 and not _MEASURE_NAME.search(name):
            cats.append(name)                                # e.g. pclass, performance_score 1-5
        elif numeric:
            nums.append(name)
        elif ex and _NUMBER_TEXT.match(ex) and uniq is not None and uniq > 30:
            num_text.append(name)                            # numbers stored as text (messy files)
        elif uniq is not None and 2 <= uniq <= 30 and uniq < n_rows:
            cats.append(name)
    nums = [n for n in nums + num_text if not _GEO_NAME.search(n)] or nums + num_text   # coordinates are not measures
    nums.sort(key=_measure_rank)                             # revenue/value/... first; stable keeps file order
    lines = []
    sheets_ok = [s for s in pv.get("sheets", []) if not s.get("error") and s.get("columns")]
    if len(sheets_ok) > 1:
        lines.append(f"File có {len(sheets_ok)} sheet; phân tích chủ yếu sheet \"{sheet['name']}\", "
                     "nối với sheet khác qua cột chung nếu có.")
    if num_text:
        lines.append(f"Các cột {', '.join(num_text[:4])} là số nhưng lưu dạng chữ: đổi sang số cẩn thận, "
                     "báo số giá trị không đổi được, không để mất dữ liệu.")
    missing = [str(c["name"]) for c in sheet["columns"] if c.get("missing")]
    if missing or sheet.get("duplicates"):
        what = []
        if missing:
            what.append(f"giá trị thiếu (các cột {', '.join(missing[:4])}{', ...' if len(missing) > 4 else ''})")
        if sheet.get("duplicates"):
            what.append(f"{sheet['duplicates']} dòng trùng")
        lines.append(f"Kiểm tra và xử lý {' và '.join(what)} trước khi phân tích; nói rõ đã xử lý thế nào.")
    if nums and cats:
        lines.append(f"So sánh {nums[0]} (tổng và trung bình) theo {cats[0]}; vẽ biểu đồ cột và nêu nhóm cao nhất, thấp nhất.")
        if len(cats) > 1:
            lines.append(f"Xem {nums[0]} thay đổi thế nào theo cả {cats[0]} và {cats[1]}.")
    if nums and dates:
        lines.append(f"Xu hướng của {nums[0]} theo {dates[0]} (gộp theo tháng hoặc năm nếu hợp lý); vẽ biểu đồ đường.")
    if len(nums) >= 2:
        lines.append(f"Tương quan giữa các cột số ({', '.join(nums[:5])}); chỉ ra cặp tương quan mạnh nhất.")
    elif len(nums) == 1:
        lines.append(f"Phân phối của {nums[0]}: giá trị điển hình, độ lệch và giá trị ngoại lai; vẽ histogram.")
    if cats and not nums:
        lines.append(f"Tần suất các nhóm trong {', '.join(cats[:3])}; vẽ biểu đồ cột.")
    if not lines:
        return ""
    lines.append("Kết luận bằng 3-5 phát hiện chính, mỗi phát hiện có con số cụ thể.")
    return "\n".join(f"- {line}" for line in lines)[:open_mode.MAX_USER_PROMPT]


MULTI_FILE_PROMPT = ("- Với mỗi file: kiểm tra dữ liệu thiếu và dòng trùng, mô tả các cột chính.\n"
                     "- So sánh các nhóm quan trọng và xu hướng theo thời gian nếu có; vẽ biểu đồ cho kết quả.\n"
                     "- Kết luận bằng 3-5 phát hiện chính, mỗi phát hiện có con số cụ thể.")


def autofill_prompt(state, key: tuple, suggestion: str) -> None:
    """Put the suggestion in the request box when the file selection changes, never over text the user wrote."""
    if state.get("prompt_for") == key and "user_prompt" in state:     # Streamlit drops the key of a widget that
        return                                                       # was not drawn (e.g. while in chat mode)
    current = (state.get("user_prompt") or "").strip()
    if not current or current == (state.get("prompt_suggested") or "").strip():
        state["user_prompt"] = suggestion
    state["prompt_for"], state["prompt_suggested"] = key, suggestion


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def show_preview(st, pv: dict) -> None:
    sheets = pv["sheets"]
    tabs = st.tabs([str(s["name"] or pv["file"]) for s in sheets]) if len(sheets) > 1 else [st.container()]
    for tab, s in zip(tabs, sheets):
        with tab:
            if s["error"]:
                st.error(f"Không đọc được sheet: {s['error']}")
                continue
            src = s.get("source", {})
            notes = []
            if src.get("skipped_title_lines"):
                notes.append(f"bỏ {src['skipped_title_lines']} dòng mô tả trước tiêu đề")
            if src.get("header_row"):
                notes.append(f"tiêu đề ở dòng {src['header_row'] + 1}")
            if src.get("bad_lines_skipped"):
                notes.append("đã bỏ qua các dòng sai số cột")
            if src.get("sep"):
                notes.append(f"phân cách {src['sep']!r}, thập phân {src['decimal']!r}, mã hóa {src['encoding']}")
            if s.get("duplicates"):
                notes.append(f"{s['duplicates']} dòng trùng")
            st.caption(f"{s['shape'][0]} dòng x {s['shape'][1]} cột" + ("; " + "; ".join(notes) if notes else ""))
            t_rows, t_cols, t_stats = st.tabs(["Dòng đầu", "Cột", "Thống kê cột số"])
            t_rows.dataframe(s["head"], width="stretch")
            n = max(s["shape"][0], 1)
            t_cols.dataframe([{"Cột": c["name"], "Kiểu": c["dtype"], "Thiếu": c["missing"],
                               "% thiếu": round(100 * c["missing"] / n, 1), "Số giá trị khác nhau": c.get("unique"),
                               "Ví dụ": c["example"]} for c in s["columns"]], width="stretch", hide_index=True)
            if s.get("stats") is not None:
                t_stats.dataframe(s["stats"], width="stretch")
            else:
                t_stats.caption("Không có cột số.")


def show_code(st, out: dict, key: str) -> None:
    """Every code block the agent executed, plus the same steps as a downloadable notebook."""
    log_path = out.get("log_path")
    if not log_path or not Path(log_path).is_file():
        return
    steps = notebook.code_steps(notebook.read_log(log_path))
    if not steps:
        return
    with st.expander(f"Code agent đã chạy ({len(steps)} bước)", expanded=False):
        for s in steps:
            st.markdown(f"**Bước {s['step']}**" + ("" if s["ok"] else " — lỗi"))
            st.code(s["code"], language="python")
            if s["stdout"]:
                st.text(s["stdout"])
            if not s["ok"]:
                st.error(s["error"])
    st.download_button("Tải notebook (.ipynb)", notebook.notebook_json(log_path, out["data_dir"], out["file"]),
                       file_name=f"eda_{Path(out['file']).stem}.ipynb", mime="application/x-ipynb+json",
                       key=f"dl_nb_{key}")


def show_result(st, out: dict, key: str) -> None:
    res = out["result"]
    p1, g, p2 = res["phase1"], res.get("grounding") or {}, res.get("phase2") or {}
    if res.get("user_prompt"):
        st.info(f"Yêu cầu của bạn: {res['user_prompt']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pha 1: số bước", f"{p1['steps']}/{p1['max_steps']}", p1["status"])
    c2.metric("Lần chạy code / lỗi", f"{p1['n_exec']} / {p1['n_exec_errors']}")
    c3.metric("Con số không có nguồn (chỉ số thô)", f"{g.get('ungrounded', '-')}/{g.get('numbers', '-')}")
    if p2.get("status") == "incomplete":
        why = {"retry_exhausted": f"agent gặp {p1['n_exec_errors']} lỗi code liên tiếp và hết số lần tự sửa",
               "max_steps": f"agent chưa kết thúc sau {p1['max_steps']} bước",
               "time_budget": "đã hết giới hạn thời gian đặt ở thanh bên"}.get(p1["status"], f"trạng thái {p1['status']}")
        st.warning(f"Phân tích chưa hoàn tất ({why}); không có báo cáo 7 mục. Có thể thử lại hoặc dùng một tệp khác.")
    t = res.get("timing")
    if t:
        with st.expander(f"Thời gian và tốc độ: tổng {t['total_s']:.0f}s", expanded=False):
            st.dataframe(timing_rows(t), width="stretch", hide_index=True)
    if p1.get("guard_gave_up"):
        st.warning("Không đạt ngưỡng biểu đồ: agent không tạo đủ biểu đồ sau các lần nhắc, nên báo cáo có thể không có biểu đồ.")
    if p2.get("cjk_flag"):
        st.warning(f"Báo cáo còn {p2['cjk_chars']} ký tự CJK chưa thay được (ví dụ: {p2['cjk_sample']}).")
    show_code(st, out, key)
    show_outputs(st, out.get("out_dir"), key)
    st.button("Hỏi tiếp trong Trò chuyện", key=f"go_chat_{key}", on_click=go_chat, args=(st.session_state,),
              help="Mở chế độ Trò chuyện trên file này; câu đầu kèm kết quả này làm ngữ cảnh.")
    if out["error"]:
        st.error(f"Không có báo cáo: {out['error']}")
        return
    html_text = out["html_path"].read_text(encoding="utf-8")
    st.iframe(html_text, height=1400)
    st.download_button("Tải báo cáo HTML", html_text, file_name=f"report_{Path(out['file']).stem}.html",
                       mime="text/html", key=f"dl_html_{key}")
    st.download_button("Tải báo cáo Markdown", out["report_md_path"].read_text(encoding="utf-8"),
                       file_name=f"report_{Path(out['file']).stem}.md", mime="text/markdown", key=f"dl_md_{key}")


MULTI_OVERRIDES = {"multi_file": True}
PLAN_OVERRIDES = {"plan_review": True}
MULTI_JOIN_PROMPT = ("- Tìm cột khoá chung giữa file chính và các file phụ; nối chúng lại và in số dòng trước và sau khi nối.\n"
                     "- Kiểm tra các dòng không khớp khoá khi nối (mất dòng, trùng dòng).\n"
                     "- So sánh các chỉ số chính theo nhóm lấy từ file phụ; vẽ biểu đồ cho kết quả.\n"
                     "- Kết luận bằng 3-5 phát hiện chính, mỗi phát hiện có con số cụ thể.")


def plan_box(st, run_jobs: list, cfg, can_run: bool, make_llm, request: str, others: list[str]) -> str | None:
    """plan_review: None = off; "" = on but no plan yet (the run waits); else the plan text the user approved."""
    if len(run_jobs) != 1:
        return None
    if not st.checkbox("Duyệt kế hoạch trước khi chạy", key="plan_mode",
                       help="Agent đề xuất 3-5 bước (một lượt gọi LLM, không chạy code); bạn sửa rồi mới bấm Phân tích. "
                            "Kế hoạch được gửi cho agent như một yêu cầu của bạn. Chưa được đánh giá."):
        return None
    root, rel = run_jobs[0]
    target = (str(root / rel), tuple(others))
    if st.session_state.get("plan_for") != target:            # another file: the old plan does not apply
        st.session_state["plan_text"], st.session_state["plan_for"] = "", target
    if st.button("Đề xuất kế hoạch", key="plan_propose", disabled=not can_run):
        with st.spinner(f"Đang đề xuất kế hoạch với {cfg.model}..."):
            try:
                st.session_state["plan_text"] = open_mode.propose_plan(cfg.replace(**PLAN_OVERRIDES), make_llm(), root,
                                                                       rel, request, others)
            except Exception as e:                                       # noqa: BLE001 - shown to the user
                st.error(f"Không đề xuất được kế hoạch: {type(e).__name__}: {e}")
    plan = st.text_area("Kế hoạch (sửa tuỳ ý; để trống thì chưa chạy được)", key="plan_text", height=170,
                        max_chars=1500)
    return plan.strip()


MODE_REPORT, MODE_ASK, MODE_CHAT = "Báo cáo EDA", "Hỏi nhanh", "Trò chuyện"
CHAT_OVERRIDES = {"chat_mode": True}
CHAT_SEED_MAX = 3                 # earlier report / quick answers of the same file given to a new chat as context
CHAT_SEED_CHARS = 800
PREVIEW_ROWS = 200


def go_chat(state) -> None:
    """Button callback: switch the page to the chat mode (before the radio is drawn)."""
    state["mode"] = MODE_CHAT


def chat_seed(state, rel: str) -> list[tuple[str, str]]:
    """Context for a NEW chat on `rel`: the last report and quick answers of this file in this browser session."""
    seed = []
    for out in state.get("results") or []:
        md = out.get("report_md_path")
        if out.get("file") == rel and md and Path(md).is_file():
            text = Path(md).read_text(encoding="utf-8")
            sec7 = text.split("## 7.", 1)[-1] if "## 7." in text else text
            seed.append(("(báo cáo EDA tự động của file này: phát hiện chính)", " ".join(sec7.split())[:CHAT_SEED_CHARS]))
    for out in reversed(state.get("ask_results") or []):          # stored newest first
        if out.get("file") == rel and out.get("status") == "final":
            a = out.get("final_text") or ""
            if out.get("answer_found"):
                a += " | answer = " + json.dumps(out["answer"], ensure_ascii=False, default=str)
            seed.append((out["question"], " ".join(a.split())[:CHAT_SEED_CHARS]))
    return seed[-CHAT_SEED_MAX:]


def show_turn(st, s, t, key: str) -> None:
    with st.chat_message("user"):
        st.text(t.message)
    with st.chat_message("assistant"):
        if t.status == "running":
            st.caption("Đang xử lý...")
            return
        if t.final_text:
            body, n = chat.highlight_html(t.final_text, (t.grounding or {}).get("ungrounded_tokens") or [])
            st.markdown(body, unsafe_allow_html=True)
            if n:
                st.caption(f"{n} con số tô vàng không khớp số nào code đã in trong phiên: cần kiểm tra "
                           "(không có nghĩa là sai).")
        if t.status == "stopped":
            st.warning("Đã dừng theo yêu cầu. Phiên đã kết thúc, các biến trong bộ nhớ đã mất.")
        elif t.status != "final":
            st.error(f"Chưa trả lời được (trạng thái {t.status}" + (f": {t.error}" if t.error else "") + ").")
        if t.answer_found:
            rows = answer_table(t.answer)
            if rows is not None:
                st.dataframe(rows, width="stretch", hide_index=True)
            elif not isinstance(t.answer, (int, float, str, bool)):
                st.code(json.dumps(t.answer, ensure_ascii=False, indent=1, default=str), language="json")
        for name, desc, table in t.tables:
            import pandas as pd
            st.caption(f"Bảng `{name}` vừa tạo hoặc thay đổi: {desc.split(', columns')[0]} "
                       f"(hiện {len(table['data'])} dòng đầu)")
            st.dataframe(pd.DataFrame(table["data"], columns=table["columns"]), width="stretch", hide_index=True)
        for i, p in enumerate(t.figures):
            try:
                import plotly.io as pio
                st.plotly_chart(pio.from_json(p.read_text(encoding="utf-8")), key=f"fig_{key}_{i}")
            except (OSError, ValueError) as e:
                st.caption(f"Không hiện được biểu đồ {p.name}: {e}")
        for i, p in enumerate(t.files):
            if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_DOWNLOAD_MB * 1024 * 1024:
                continue
            if p.suffix.lower() in (".csv", ".tsv"):
                try:
                    import pandas as pd
                    st.dataframe(pd.read_csv(p, nrows=PREVIEW_ROWS, sep="\t" if p.suffix.lower() == ".tsv" else ","),
                                 width="stretch")
                except Exception as e:                                   # noqa: BLE001 - preview only
                    st.caption(f"Không xem trước được {p.name}: {e}")
            st.download_button(f"Tải {p.name} ({p.stat().st_size / 1024:.1f} KB)", p.read_bytes(), file_name=p.name,
                               mime=MIME.get(p.suffix.lower(), "application/octet-stream"), key=f"dl_chat_{key}_{i}")
        st.caption(f"{t.steps} bước, {t.n_exec} lần chạy code ({t.n_exec_errors} lỗi), {t.duration_s:.0f}s.")
        show_code(st, {"log_path": t.log_path, "data_dir": s.data_dir, "file": s.data_rel}, key)


def chat_panel(st, jobs: list, cfg, can_run: bool, make_llm, others: list[str] | None = None) -> None:
    """Several messages on one sandbox session (chat.ChatSession). The agent runs in a thread; the page polls it."""
    chat.start_reaper()
    if not jobs:
        st.info("Chọn một file dữ liệu để bắt đầu trò chuyện.")
        return
    if len(jobs) > 1 and not others:
        st.info(f"Trò chuyện dùng một file: {jobs[0][1]}. Bỏ chọn các file khác, hoặc tick \"Phân tích chung\".")
    root, rel = jobs[0]
    ccfg = cfg.replace(**CHAT_OVERRIDES)
    key = (str(root / rel), tuple(others or ()), ccfg.model, ccfg.ollama_url, ccfg.docker_image, ccfg.sandbox_mode,
           ccfg.chat_max_steps)
    s = st.session_state.get("chat")
    if s is not None and st.session_state.get("chat_key") != key and not s.is_running():
        s.close()                                              # another file or setting: a new session next time
        st.session_state["chat"] = s = None
    c1, c2 = st.columns([3, 1])
    c1.caption(f"Phiên Python giữ biến giữa các câu; mỗi câu tối đa {ccfg.chat_max_steps} bước. Phiên rảnh quá "
               f"{ccfg.chat_idle_minutes:g} phút thì tự đóng. Chế độ này chưa được đánh giá.")
    if c2.button("Phiên mới", key="chat_new", disabled=s is not None and s.is_running()):
        if s is not None:
            s.close()
        st.session_state["chat"] = s = None
    if s is None and chat_seed(st.session_state, rel):
        st.caption("Câu đầu sẽ kèm ngữ cảnh từ báo cáo / câu hỏi nhanh trước đó của file này (biến của chúng không còn).")
    if s is not None:
        for t in s.turns:
            show_turn(st, s, t, f"{s.id}_{t.n}")
        if s.closed and not s.is_running():
            st.info("Phiên đã đóng (đã dừng hoặc rảnh quá lâu). Gửi câu mới để mở phiên mới; biến cũ không còn.")
        done = [(t.message, t.log_path) for t in s.turns if t.status != "running" and t.log_path]
        if done:
            st.download_button(f"Tải notebook cả cuộc trò chuyện ({len(done)} câu, .ipynb)",
                               notebook.chat_notebook_json(done, s.data_dir, s.data_rel),
                               file_name=f"chat_{Path(rel).stem}.ipynb", mime="application/x-ipynb+json",
                               key=f"dl_chat_nb_{s.id}_{len(done)}")
    running = s is not None and s.is_running()
    if running:
        @st.fragment(run_every=1.0)
        def live():
            if not s.is_running():
                st.rerun()
            t = s.turns[-1] if s.turns else None
            for line in (t.progress[-3:] if t else []):
                st.caption(line)
            if st.button("Dừng", key="chat_stop", type="secondary"):
                s.stop()
                st.rerun()
        live()
    # always drawn (disabled while a message runs) so the page layout does not jump when a run starts or ends
    message = st.chat_input("Hỏi về dữ liệu (câu sau có thể dùng kết quả câu trước)", key="chat_input",
                            disabled=not can_run or running, max_chars=chat.MAX_MESSAGE)
    if message and not running:
        if s is None or s.closed:
            try:
                s = chat.ChatSession(ccfg, make_llm(), root, rel, seed=chat_seed(st.session_state, rel),
                                     other_rels=others).start()
            except Exception as e:                                       # noqa: BLE001 - e.g. Docker not running
                st.error(f"Không mở được phiên: {type(e).__name__}: {e}")
                return
            st.session_state["chat"], st.session_state["chat_key"] = s, key
        t0 = time.perf_counter()

        def on_event(turn, rec):
            line = progress_line(rec, time.perf_counter() - t0)
            if line:
                turn.progress.append(line.replace("Pha 1, ", ""))
        s.ask_async(message, on_event=on_event)
        st.rerun()


MAX_ASK_HISTORY = 20


def ask_panel(st, jobs: list, cfg, can_run: bool, make_llm, others: list[str] | None = None) -> None:
    """Quick questions on ONE file; answers of this browser session are kept, newest first."""
    if len(jobs) > 1 and not others:
        st.info(f"Hỏi nhanh dùng một file: đang hỏi trên {jobs[0][1]}. Bỏ chọn các file khác, hoặc tick \"Phân tích chung\".")
    question = st.text_area("Câu hỏi về dữ liệu", key="ask_question", max_chars=MAX_QUESTION, height=90,
                            placeholder="Ví dụ: Doanh thu trung bình mỗi tháng của từng khu vực là bao nhiêu? "
                                        "Hoặc: làm sạch dữ liệu rồi lưu ra file clean.csv để tải về.",
                            help="Mỗi câu hỏi chạy riêng (sandbox mới, chưa nhớ câu trước). Muốn có file để tải, "
                                 "hãy nói rõ trong câu hỏi, ví dụ 'lưu ra file clean.csv'.")
    if st.button("Hỏi", type="primary", disabled=not can_run or not jobs or not question.strip()):
        root, rel = jobs[0]
        with st.status(f"Đang trả lời trên {rel} với {cfg.model}...", expanded=True) as box:
            line, t_start = st.empty(), time.perf_counter()

            def on_event(rec):
                text = progress_line(rec, time.perf_counter() - t_start)
                if text:
                    line.write(text)
            out = ask_question(root, rel, cfg, make_llm(), question, on_event=on_event, other_rels=others)
            box.update(label=f"{rel}: {out['status']}, {time.perf_counter() - t_start:.0f}s",
                       state="complete" if out["status"] == "final" else "error", expanded=False)
        st.session_state["ask_results"] = ([out] + (st.session_state.get("ask_results") or []))[:MAX_ASK_HISTORY]
    for i, out in enumerate(st.session_state.get("ask_results") or []):
        with st.container(border=True):
            show_answer(st, out, f"ask{i}_{out['run_dir'].name}")


def main() -> None:
    import pandas as pd
    import streamlit as st
    from llm import OllamaClient

    @st.cache_data(show_spinner="Đang đọc dữ liệu...")
    def cached_preview(path: str, mtime: float) -> dict:
        return preview(path)

    st.set_page_config(page_title="ReAct EDA Agent", layout="wide")
    st.title("ReAct EDA Agent: phân tích khám phá dữ liệu tự động")
    warning_box = st.empty()                                   # filled once the model is known (sidebar)
    st.caption("Chọn thư mục dữ liệu, xem trước, (tuỳ chọn) viết yêu cầu phân tích của bạn. Agent tự chạy code trong sandbox "
               "(pha 1), rồi viết báo cáo tiếng Việt bằng một lượt gọi LLM, không chạy thêm code (pha 2).")
    cfg = load_config()
    if pd.__version__ != PINNED_PANDAS:
        st.warning(f"Streamlit đang chạy với pandas {pd.__version__} (dự án pin {PINNED_PANDAS}): có thể bạn không mở app "
                   "bằng .venv. Hãy chạy `.\\.venv\\Scripts\\streamlit.exe run app.py`.")
    with st.sidebar:
        st.subheader("Kết nối LLM")
        typed = st.text_input("URL Ollama (tunnel Kaggle)", value=cfg.ollama_url, key="ollama_url",
                              help="Dán URL cloudflared in ra trong notebook Kaggle, ví dụ "
                                   "https://xxxx.trycloudflare.com. URL đổi mỗi lần chạy lại notebook.")
        url = normalize_url(typed)
        if url is None:
            st.error("URL không hợp lệ: cần dạng https://xxxx.trycloudflare.com")
        else:
            cfg = cfg.replace(ollama_url=url)
            if "localhost" in url or "127.0.0.1" in url:
                st.info("Đang dùng Ollama trên máy này. Nếu Ollama chạy trên Kaggle, hãy dán URL tunnel vào ô trên.")
        st.subheader("Cấu hình")
        choices = MODEL_CHOICES if cfg.model in MODEL_CHOICES else [cfg.model] + MODEL_CHOICES
        model = st.selectbox("Model", choices + [OTHER_MODEL], index=choices.index(cfg.model), key="model",
                             help="qwen2.5-coder:14b là model của mọi kết quả đánh giá. Model khác phải được pull trên "
                                  "Kaggle trước (AGENT_MODEL trong notebook). Qwen3.x tự chạy với thinking tắt.")
        if model == OTHER_MODEL:
            model = st.text_input("Tên model trong Ollama", key="model_custom").strip() or cfg.model
        max_steps = st.number_input("Số bước tối đa (pha 1)", 3, 40, int(cfg.open_max_steps), key="max_steps")
        step_timeout = st.number_input("Timeout mỗi lần chạy code (giây)", 5, 600, int(cfg.step_timeout_s),
                                       key="step_timeout", help="Code chạy lâu hơn bị dừng; agent nhận lỗi và tự sửa.")
        budget_min = st.number_input("Giới hạn thời gian pha 1 (phút, 0 = không giới hạn)", 0, 120, 0,
                                     key="time_budget_min", help="Hết giờ thì dừng phân tích; báo cáo không được viết.")
        cfg = cfg.replace(model=model, open_max_steps=int(max_steps), step_timeout_s=float(step_timeout),
                          time_budget_s=float(budget_min) * 60)
        cfg = cfg.replace(**token_limits(cfg, model))
        if model != EVALUATED_MODEL:
            st.info("Model khác model đã đánh giá: kết quả không so được trực tiếp với các số đo trong luận văn.")
        if is_thinking_model(model):
            st.caption(f"Qwen3.x: mỗi lượt trả lời tối đa {cfg.num_predict} token (context {cfg.num_ctx}), "
                       "để khối code không bị cắt giữa chừng.")
        cfg = cfg.replace(docker_image=sandbox_image(cfg))
        if cfg.sandbox_mode == "docker" and cfg.docker_image != DEMO_IMAGE:
            st.caption(f"Image `{DEMO_IMAGE}` (có statsmodels) chưa được build; đang dùng `{cfg.docker_image}`. Build: "
                       f"`docker build -t {DEMO_IMAGE} -f sandbox/Dockerfile.demo .`")
        st.caption(f"Sandbox: `{cfg.sandbox_mode}` (`{cfg.docker_image}`). Chế độ `open_guard_lite`: người viết báo cáo chỉ dùng output đã "
                   "chạy; phân tích chưa xong thì không viết báo cáo.")
        if st.button("Kiểm tra kết nối LLM", disabled=url is None):
            h = OllamaClient(cfg).health(warmup=False)
            if h.get("ok"):
                st.success(f"Sẵn sàng: {cfg.ollama_url}")
            else:
                st.error(f"Không kết nối được {cfg.ollama_url}: {h.get('error')}")

    warning_box.warning(demo_warning(cfg.model), icon="⚠️")
    source = st.radio("Nguồn dữ liệu", ["Thư mục trên máy", "Tải một file lên"], horizontal=True, key="source")
    jobs: list[tuple[Path, str]] = []                          # (folder, relative file) to analyze
    if source == "Thư mục trên máy":
        folder_text = st.text_input("Đường dẫn thư mục dữ liệu", value=str(DEFAULT_FOLDER), key="folder_path",
                                    help="Thư mục chứa csv, tsv, txt, xlsx, json, jsonl, parquet (tìm tới 4 cấp thư mục con). "
                                         "Mặc định là demo_data, đã sắp theo chủ đề.")
        try:
            root, files = list_data_files(folder_text)
        except UploadError as e:
            st.error(str(e))
            files, root = [], None
        if root is not None:
            if not files:
                st.warning(f"Không có file dữ liệu được hỗ trợ trong {root} (hỗ trợ: {', '.join(SUPPORTED)}).")
            else:
                st.dataframe(files, width="stretch", hide_index=True,
                             column_config={"rel": "File", "format": "Loại", "size_kb": "KB"})
                picked = st.multiselect("File cần phân tích (chọn một hoặc nhiều)", [f["rel"] for f in files],
                                        default=[files[0]["rel"]], key="picked_files")
                jobs = [(root, rel) for rel in picked]
    else:
        upload = st.file_uploader("Tệp dữ liệu", type=[s.lstrip(".") for s in SUPPORTED])
        if upload is not None:
            try:
                folder, fname = save_upload(upload.name, upload.getvalue(), Path(cfg.runs_dir) / "_uploads")
                jobs = [(folder, fname)]
            except UploadError as e:
                st.error(str(e))

    previews = {}
    for root, rel in jobs:                                     # preview before analysing
        with st.expander(f"Xem trước dữ liệu: {rel}", expanded=len(jobs) == 1):
            p = root / rel
            try:
                previews[rel] = cached_preview(str(p), p.stat().st_mtime)
                show_preview(st, previews[rel])
            except DataLoadError as e:
                st.error(f"Không đọc được file: {e}")

    others: list[str] = []
    if len(jobs) > 1 and len({str(r) for r, _ in jobs}) == 1:
        if st.checkbox("Phân tích chung các file đã chọn (agent được nạp và nối các file)", key="multi_file",
                       help=f"Agent chạy trên file chính và được biết đường dẫn cùng các cột của tối đa "
                            f"{cfg.multi_file_max} file còn lại, để tự nạp và nối khi cần. Chưa được đánh giá."):
            main_rel = st.selectbox("File chính", [rel for _, rel in jobs], key="main_file")
            jobs = sorted(jobs, key=lambda j: j[1] != main_rel)          # main file first, the others keep order
            others = [rel for _, rel in jobs[1:]][: cfg.multi_file_max]
            cfg = cfg.replace(**MULTI_OVERRIDES)
            st.caption(f"File chính: {jobs[0][1]}. File phụ: {', '.join(others)}.")
    mode = st.radio("Chế độ", [MODE_REPORT, MODE_ASK, MODE_CHAT], horizontal=True, key="mode",
                    help="Báo cáo EDA: agent tự khám phá dữ liệu rồi viết báo cáo 7 mục. Hỏi nhanh: một câu hỏi, "
                         "agent viết code tính ra câu trả lời ngắn, không viết báo cáo. Trò chuyện: hỏi nhiều lượt "
                         "trên cùng một phiên Python, câu sau dùng lại biến của câu trước.")
    if mode == MODE_ASK:
        ask_panel(st, jobs, cfg, url is not None, lambda: OllamaClient(cfg), others)
        return
    if mode == MODE_CHAT:
        chat_panel(st, jobs, cfg, url is not None, lambda: OllamaClient(cfg), others)
        return
    run_jobs = jobs[:1] if others else jobs                    # "Phân tích chung": one run, the others as extra files
    if jobs:
        suggestion = (MULTI_JOIN_PROMPT if others else suggest_prompt(previews.get(jobs[0][1])) if len(jobs) == 1
                      else MULTI_FILE_PROMPT)
        autofill_prompt(st.session_state, tuple(str(r / rel) for r, rel in jobs) + (("join",) if others else ()),
                        suggestion)
        if suggestion and st.button("Dùng lại prompt gợi ý", key="reset_prompt",
                                    help="Thay nội dung ô bên dưới bằng prompt gợi ý từ dữ liệu."):
            st.session_state["user_prompt"] = suggestion
    prompt = st.text_area("Yêu cầu phân tích của bạn (tuỳ chọn)", key="user_prompt", max_chars=open_mode.MAX_USER_PROMPT, height=170,
                          placeholder="Ví dụ: So sánh tỉ lệ sống sót theo giới tính và hạng vé; vẽ biểu đồ cho kết quả đó.",
                          help="Tự điền gợi ý từ dữ liệu khi chọn file; sửa hoặc xoá tuỳ ý. Agent vẫn làm EDA tổng quát, rồi làm thêm "
                               "yêu cầu này và trả lời trong mục 7 của báo cáo.")
    plan = plan_box(st, run_jobs, cfg, url is not None, lambda: OllamaClient(cfg), prompt, others)
    if st.button("Phân tích", type="primary", disabled=url is None or not jobs or plan == ""):
        if plan:
            prompt = ((prompt or "").strip() + "\n\n" + P.PLAN_REQUEST_VI.format(plan=plan)).strip()
        llm = OllamaClient(cfg)
        results = []
        bar = st.progress(0.0)
        for i, (root, rel) in enumerate(run_jobs):
            with st.status(f"Đang phân tích {rel} ({i + 1}/{len(run_jobs)}) với {cfg.model}...", expanded=True) as box:
                line, t_start = st.empty(), time.perf_counter()

                def on_event(rec, line=line, t_start=t_start):
                    text = progress_line(rec, time.perf_counter() - t_start)
                    if text:
                        line.write(text)
                out = analyze_file(root, rel, cfg, llm, prompt, on_event=on_event, other_rels=others)
                total = (out["result"].get("timing") or {}).get("total_s") or time.perf_counter() - t_start
                box.update(label=f"{rel}: {out['result']['phase1']['status']}, {total:.0f}s",
                           state="error" if out["error"] else "complete", expanded=False)
            results.append(out)
            bar.progress((i + 1) / len(run_jobs))
        st.session_state["results"] = results             # survives the reruns caused by the download buttons
    results = st.session_state.get("results") or []
    if len(results) == 1:
        show_result(st, results[0], "0")
    elif results:
        for tab, (i, out) in zip(st.tabs([r["file"] for r in results]), enumerate(results)):
            with tab:
                show_result(st, out, str(i))


if __name__ == "__main__":
    main()
