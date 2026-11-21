"""Streamlit demo (GD7): upload a data file -> open mode (agent does the EDA and
writes the report) -> the HTML report of report.py, shown in the page.

Run (from the project root, with the Kaggle tunnel URL in EDA_OLLAMA_URL):
    .venv\\Scripts\\streamlit.exe run app.py

The page only collects the file and displays results; all work is done by
analyze_upload(), which calls exactly open_mode.run_open() and
report.build_open_report() (the functions used for the evaluated reports).
"""
from __future__ import annotations

import re
import sys
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import open_mode  # noqa: E402
import report  # noqa: E402
from config import load_config  # noqa: E402

SUPPORTED = (".csv", ".tsv", ".txt", ".xlsx", ".json", ".jsonl", ".parquet")
MAX_UPLOAD_MB = 50
PINNED_PANDAS = "2.2.3"          # requirements: pandas 3.x changes the string dtype
# Demo configuration, decided by the pre-registered criteria in eval/open_guard_registration.md:
# open_guard_lite met C1 and C3 on open-lite-s42 (eval/OPEN_FACTCHECK_lite_s42.md); open_guard stays OFF.
DEMO_OVERRIDES = {"open_guard_lite": True, "open_guard": False, "error_hint_v2": True,
                  "report_writer_v2": True, "open_guard_v2": True}
# Fixed warning shown on every page (share from eval/OPEN_FACTCHECK_lite_s42.md: 7/43 claims wrong or fabricated)
DEMO_WARNING = ("Báo cáo do model 14B viết; khoảng 16% khẳng định có thể sai, "
                "hãy kiểm tra số liệu trước khi dùng.")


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


def analyze_upload(name: str, data: bytes, cfg=None, llm=None) -> dict:
    """Upload -> open mode (phase 1 EDA + phase 2 one writer call) -> HTML report."""
    cfg = (cfg or load_config()).replace(**DEMO_OVERRIDES)
    if llm is None:
        from llm import OllamaClient
        llm = OllamaClient(cfg)
    runs = Path(cfg.runs_dir)
    folder, fname = save_upload(name, data, runs / "_uploads")
    ucfg = cfg.replace(datasets_dir=str(folder))
    run_dir = runs / f"app-{folder.name}"
    open_mode.prepare_manifest(run_dir, ucfg)
    res = open_mode.run_open(ucfg, llm, fname, run_dir)
    out = {"result": res, "html_path": None, "report_md_path": None, "error": None}
    p2 = res.get("phase2") or {}
    if p2.get("status") in ("ok", "incomplete"):          # "incomplete" (open_guard): a notice, not a report
        rep_dir = report.build_open_report(run_dir, res["name"], fname, folder, runs / "_reports")
        out["html_path"] = rep_dir / "report.html"
        out["report_md_path"] = run_dir / "open" / res["name"] / "report_agent.md"
    else:
        out["error"] = p2.get("error") or p2.get("skipped") or "không viết được báo cáo"
    return out


def main() -> None:
    import streamlit as st
    import streamlit.components.v1 as components
    from llm import OllamaClient

    st.set_page_config(page_title="ReAct EDA Agent", layout="wide")
    st.title("ReAct EDA Agent: phân tích khám phá dữ liệu tự động")
    st.warning(DEMO_WARNING, icon="⚠️")
    st.caption("Tải lên một tệp dữ liệu. Agent tự chạy code trong sandbox để phân tích (pha 1), rồi viết báo cáo "
               "tiếng Việt bằng một lượt gọi LLM, không chạy thêm code (pha 2).")
    cfg = load_config()
    import pandas as pd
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
        st.write(f"Model: `{cfg.model}`  \nSandbox: `{cfg.sandbox_mode}`  \nTối đa {cfg.open_max_steps} bước  \n"
                 "Chế độ: `open_guard_lite` (người viết báo cáo chỉ dùng output đã chạy; "
                 "phân tích chưa xong thì không viết báo cáo)")
        if st.button("Kiểm tra kết nối LLM", disabled=url is None):
            h = OllamaClient(cfg).health(warmup=False)
            if h.get("ok"):
                st.success(f"Sẵn sàng: {cfg.ollama_url}")
            else:
                st.error(f"Không kết nối được {cfg.ollama_url}: {h.get('error')}")
    up = st.file_uploader("Tệp dữ liệu", type=[s.lstrip(".") for s in SUPPORTED])
    if up is None or not st.button("Phân tích", type="primary", disabled=url is None):
        return
    with st.spinner("Agent đang phân tích dữ liệu và viết báo cáo (vài phút)..."):
        try:
            out = analyze_upload(up.name, up.getvalue(), cfg)
        except UploadError as e:
            st.error(str(e))
            return
    res = out["result"]
    p1, g = res["phase1"], res.get("grounding") or {}
    c1, c2, c3 = st.columns(3)
    c1.metric("Pha 1: số bước", f"{p1['steps']}/{p1['max_steps']}", p1["status"])
    c2.metric("Lần chạy code / lỗi", f"{p1['n_exec']} / {p1['n_exec_errors']}")
    c3.metric("Con số không có nguồn (chỉ số thô)", f"{g.get('ungrounded', '-')}/{g.get('numbers', '-')}")
    p2 = res.get("phase2") or {}
    if p2.get("status") == "incomplete":
        why = {"retry_exhausted": f"agent gặp {p1['n_exec_errors']} lỗi code liên tiếp và hết số lần tự sửa",
               "max_steps": f"agent chưa kết thúc sau {p1['max_steps']} bước"}.get(p1["status"], f"trạng thái {p1['status']}")
        st.warning(f"Phân tích chưa hoàn tất ({why}); không có báo cáo 7 mục. "
                   "Có thể thử lại hoặc dùng một tệp khác.")
    if p1.get("guard_gave_up"):
        st.warning("Không đạt ngưỡng biểu đồ: agent không tạo đủ biểu đồ sau các lần nhắc, nên báo cáo có thể không có biểu đồ.")
    if p2.get("cjk_flag"):
        st.warning(f"Báo cáo có {p2['cjk_chars']} ký tự CJK (ví dụ: {p2['cjk_sample']}).")
    if out["error"]:
        st.error(f"Không có báo cáo: {out['error']}")
        return
    html_text = out["html_path"].read_text(encoding="utf-8")
    components.html(html_text, height=1400, scrolling=True)
    st.download_button("Tải báo cáo HTML", html_text, file_name="report.html", mime="text/html")
    st.download_button("Tải báo cáo Markdown", out["report_md_path"].read_text(encoding="utf-8"),
                       file_name="report.md", mime="text/markdown")


if __name__ == "__main__":
    main()
