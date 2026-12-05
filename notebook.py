"""Turn one run log (logs/<name>.jsonl) into the code view of the app and a Jupyter notebook.

Display only: it reads the log after the run and changes nothing in the agent loop.
Failed steps become markdown (not runnable cells) so that "Run All" does not stop on them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_log(log_path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(log_path).read_text(encoding="utf-8").splitlines() if x.strip()]


def code_steps(events: list[dict]) -> list[dict]:
    """Every phase-1 step whose code was really executed, in order."""
    return [{"step": e["step"], "thought": e.get("thought") or "", "code": e["code"],
             "ok": bool(e["exec"].get("ok")), "error": e["exec"].get("error"), "stdout": e.get("stdout") or ""}
            for e in events if e.get("event") == "step" and e.get("exec") and e.get("code")]


def _sandbox_dirs(events: list[dict], data_rel: str) -> dict[str, str]:
    """Sandbox folder -> notebook variable. The data folder is read from the log ('/data' in Docker);
    '/tmp' and '/output' exist only inside the container (a model may keep intermediate files there)."""
    dirs = {"/tmp": "TMP_DIR", "/output": "OUTPUT_DIR"}
    start = next((e for e in events if e.get("event") == "start"), {})
    seen = str(start.get("data_path") or "").replace("\\", "/")
    if seen.endswith(data_rel) and len(seen) > len(data_rel):
        prefix = seen[: len(seen) - len(data_rel)].rstrip("/")         # e.g. "/data"
        if prefix.startswith("/") and prefix not in dirs:
            dirs[prefix] = "DATA_DIR"
    return dirs


def _localize_paths(code: str, dirs: dict[str, str]) -> str:
    """Quoted paths that start with a sandbox folder use the notebook's real folder instead:
    '/data/a.csv' -> DATA_DIR + '/a.csv';  f'/tmp/{x}.pkl' -> f'{TMP_DIR}/{x}.pkl'."""
    if not dirs:
        return code
    names = "|".join(re.escape(d) for d in sorted(dirs, key=len, reverse=True))
    rx = re.compile(rf"(?<![\w'\"])([fF]?)(['\"])({names})(?=[/'\"])")

    def repl(m: re.Match) -> str:
        prefix, quote, folder = m.groups()
        var = dirs[folder]
        return f"{prefix}{quote}{{{var}}}" if prefix else f"{var} + {quote}"

    return rx.sub(repl, code)


def _cell(kind: str, source: str, **extra) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cell.update(extra)
    return cell


def _step_cells(events: list[dict], dirs: dict[str, str], level: str = "##") -> list[dict]:
    cells = []
    for s in code_steps(events):
        title = f"{level} Bước {s['step']}" + ("" if s["ok"] else " (lỗi)")
        note = f"{title}\n\n{s['thought']}".rstrip()
        code = _localize_paths(s["code"], dirs)
        if not s["ok"]:
            cells.append(_cell("markdown", f"{note}\n\n```python\n{code}\n```\n\nLỗi: `{s['error']}`"))
            continue
        cells.append(_cell("markdown", note))
        outputs = [{"output_type": "stream", "name": "stdout", "text": s["stdout"].splitlines(keepends=True)}] \
            if s["stdout"] else []
        cells.append(_cell("code", code, outputs=outputs))
    return cells


def _finish(cells: list[dict]) -> dict:
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i}"
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}}}


def build_chat_notebook(turns: list[tuple[str, str | Path]], data_dir: str | Path, data_rel: str) -> dict:
    """One notebook for a whole chat: (user message, log of that message) in order; same session = one kernel."""
    data_rel = data_rel.replace("\\", "/")
    logs = [(m, read_log(p)) for m, p in turns if p and Path(p).is_file()]
    dirs = _sandbox_dirs(logs[0][1] if logs else [], data_rel)
    cells = [_cell("markdown", f"# Trò chuyện với agent: {data_rel}\n\nCác câu chạy nối tiếp trong cùng một phiên Python, "
                               "như trong app. Các bước lỗi được giữ dưới dạng ghi chú."),
             _cell("code", _setup_code(data_dir))]
    for i, (message, events) in enumerate(logs, 1):
        cells.append(_cell("markdown", f"## Câu {i}\n\n> {message}"))
        cells += _step_cells(events, dirs, level="###")
    return _finish(cells)


def chat_notebook_json(turns: list[tuple[str, str | Path]], data_dir: str | Path, data_rel: str) -> str:
    return json.dumps(build_chat_notebook(turns, data_dir, data_rel), ensure_ascii=False, indent=1) + "\n"


def _setup_code(data_dir: str | Path) -> str:
    return "\n".join([
        "# Môi trường giống sandbox của agent. Cần pandas, numpy, plotly (và openpyxl/pyarrow nếu đọc xlsx/parquet).",
        "import os",
        "import sys",
        "import tempfile",
        f"sys.path.insert(0, {str(ROOT)!r})    # thư mục dự án, nơi có data.py",
        "import numpy as np",
        "import pandas as pd",
        "import plotly.express as px",
        "import plotly.graph_objects as go",
        "from data import load_data",
        "",
        f"DATA_DIR = {str(Path(data_dir).resolve())!r}    # sửa nếu chuyển dữ liệu sang nơi khác",
        "OUTPUT_DIR = '.'",
        "TMP_DIR = os.path.join(tempfile.gettempdir(), 'eda_notebook')    # thay cho /tmp của sandbox",
        "os.makedirs(TMP_DIR, exist_ok=True)",
        "answer = None",
        "",
        "def save_fig(fig, name):",
        "    fig.show()",
        "    print(f\"[save_fig] saved figure '{name}'\")    # cùng dòng thông báo như sandbox",
    ])


def build_notebook(log_path: str | Path, data_dir: str | Path, data_rel: str) -> dict:
    events = read_log(log_path)
    data_rel = data_rel.replace("\\", "/")
    dirs = _sandbox_dirs(events, data_rel)
    cells = [_cell("markdown", f"# Code agent đã chạy: {data_rel}\n\nCác bước chạy lỗi được giữ dưới dạng ghi chú. "
                               "Nếu một bước lỗi đã kịp sửa dữ liệu trước khi lỗi, kết quả chạy lại có thể khác."),
             _cell("code", _setup_code(data_dir))]
    return _finish(cells + _step_cells(events, dirs))


def notebook_json(log_path: str | Path, data_dir: str | Path, data_rel: str) -> str:
    return json.dumps(build_notebook(log_path, data_dir, data_rel), ensure_ascii=False, indent=1) + "\n"
