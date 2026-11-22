"""app.py: upload handling and analyze_upload() end to end with a scripted LLM
(subprocess sandbox): it must call exactly open_mode.run_open + report.build_open_report."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app as APP  # noqa: E402
import open_mode  # noqa: E402
import report  # noqa: E402
from config import load_config  # noqa: E402
from llm import ChatResult  # noqa: E402

REPORT = "\n".join(f"## {s}\nNội dung {i}." for i, s in enumerate(report.SECTIONS[:7], 1))


class PathAwareLLM:
    """Scripted replies; {DATA} is replaced by the DATA FILE path from the task prompt."""

    def __init__(self, replies):
        self.replies, self.calls, self.path = list(replies), [], None

    def chat(self, messages, num_predict=None, overrides=None):
        self.calls.append(messages)
        m = re.search(r"DATA FILE: (.+)", messages[1]["content"])
        if m and self.path is None:
            self.path = m.group(1).strip()
        r = self.replies.pop(0).replace("{DATA}", repr(self.path))
        return ChatResult(r, "scripted", 100, 100, 0.01, 1, "stop")


def test_safe_filename():
    assert APP.safe_filename("..\\..\\etc/my data (1).CSV") == "my_data_1.csv"
    with pytest.raises(APP.UploadError):
        APP.safe_filename("evil.exe")


def test_normalize_url():
    assert APP.normalize_url("  https://abc-def.trycloudflare.com/ ") == "https://abc-def.trycloudflare.com"
    assert APP.normalize_url('"https://abc.trycloudflare.com/api/version"') == "https://abc.trycloudflare.com"
    assert APP.normalize_url("http://localhost:11434") == "http://localhost:11434"
    assert APP.normalize_url("abc.trycloudflare.com") is None
    assert APP.normalize_url("") is None


def test_sidebar_url_field_is_used(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.delenv("EDA_OLLAMA_URL", raising=False)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    box = at.text_input(key="ollama_url")
    assert box.value == "http://localhost:11434"                # env not set -> default, with a hint
    assert any("Đang dùng Ollama trên máy này" in i.value for i in at.info)
    box.set_value("https://abc-def.trycloudflare.com/").run()
    assert not at.exception and not at.error and not at.info
    at.text_input(key="ollama_url").set_value("abc.trycloudflare.com").run()
    assert any("URL không hợp lệ" in e.value for e in at.error)


def test_save_upload_rejects_empty(tmp_path):
    with pytest.raises(APP.UploadError):
        APP.save_upload("a.csv", b"", tmp_path)


def test_analyze_upload_end_to_end(tmp_path, monkeypatch):
    cfg = load_config(env={}, sandbox_mode="subprocess", step_timeout_s=10, hard_timeout_grace_s=6,
                      runs_dir=str(tmp_path / "runs"))
    calls = []
    real_run, real_build = open_mode.run_open, report.build_open_report
    monkeypatch.setattr(open_mode, "run_open", lambda *a, **k: calls.append("run_open") or real_run(*a, **k))
    monkeypatch.setattr(report, "build_open_report",
                        lambda *a, **k: calls.append("build_open_report") or real_build(*a, **k))
    llm = PathAwareLLM([
        "```python\ndf = load_data({DATA})\nprint(df.shape)\n```",
        "```python\nanswer = {'key_findings': ['4 rows'], 'cleaning': [], 'figures': []}\nprint(answer)\n```",
        "FINAL: done",                                   # refused by open_guard_v2: no chart yet
        "```python\nfig = px.bar(df, x='city', y='sales', title='Sales')\nsave_fig(fig, 'c1')\n"
        "fig = px.histogram(df, x='sales', title='Sales distribution')\nsave_fig(fig, 'c2')\n```",
        "FINAL: done",
        REPORT,
    ])
    data = b"city,sales\nHanoi,10\nHue,20\nHanoi,30\nDa Nang,40\n"
    out = APP.analyze_upload("my sales.csv", data, cfg, llm)
    assert calls == ["run_open", "build_open_report"]
    assert out["error"] is None and out["html_path"].exists()
    assert "/_uploads/" in llm.path.replace("\\", "/") and llm.path.endswith("my_sales.csv")
    res = out["result"]
    assert res["phase2"]["llm_calls"] == 1 and res["phase2"]["code_executed"] is False
    # demo configuration: open_guard_lite (writer gets no typed answer), open_guard off
    assert res["phase1"]["open_guard_lite"] is True and res["phase1"]["open_guard"] is False
    assert res["phase2"]["answer_given_to_writer"] is False
    assert "key_findings" not in llm.calls[-1][1]["content"]
    html = out["html_path"].read_text(encoding="utf-8").split("</head>", 1)[1]
    assert "<h2>1. Tổng quan dataset</h2>" in html and "8. Phụ lục" in html
    assert len(llm.calls) == 6                         # 5 phase-1 calls (1 FINAL refused) + exactly 1 writer call
    assert res["phase1"]["open_guard_v2"] is True and res["phase1"]["n_final_refused"] == 1
    assert res["phase1"]["n_figures"] == 2 and "<figure>" in out["html_path"].read_text(encoding="utf-8")


def test_streamlit_page_renders():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("ReAct EDA Agent" in t.value for t in at.title)
    # fixed warning, always shown, exact wording
    assert APP.DEMO_WARNING == ("Báo cáo do model 14B viết; khoảng 16% khẳng định có thể sai, "
                                "hãy kiểm tra số liệu trước khi dùng.")
    assert any(w.value == APP.DEMO_WARNING for w in at.warning)


def test_demo_enables_all_post_hoc_flags_and_checks_pandas():
    assert APP.DEMO_OVERRIDES == {"open_guard_lite": True, "open_guard": False, "error_hint_v2": True, "open_guard_v2": True,
                                  "report_writer_v2": True}
    import pandas as pd
    assert pd.__version__ == APP.PINNED_PANDAS


# --------------------------------------------------------------------------
# folder import, data preview, user prompt
# --------------------------------------------------------------------------
def test_list_data_files_reads_a_folder_recursively(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.csv").write_text("c\n1\n", encoding="utf-8")
    (tmp_path / "y.xlsx").write_bytes(b"not read here")
    (tmp_path / "notes.docx").write_bytes(b"x")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "z.csv").write_text("c\n1\n", encoding="utf-8")
    root, files = APP.list_data_files(tmp_path)
    assert root == tmp_path.resolve() and [f["rel"] for f in files] == ["a/x.csv", "y.xlsx"]
    assert files[0]["format"] == "csv"
    with pytest.raises(APP.UploadError):
        APP.list_data_files(tmp_path / "missing")
    with pytest.raises(APP.UploadError):
        APP.list_data_files("")


def test_demo_data_folder_is_organised_and_complete():
    root, files = APP.list_data_files(APP.DEFAULT_FOLDER)
    rels = [f["rel"] for f in files]
    assert len(rels) == 11 and "07_du_lieu_thuc/titanic.csv" in rels and "02_nhan_su/hr.xlsx" in rels
    assert not any(r.startswith("datasets") for r in rels)
    for rel in rels:                                          # every demo file can be previewed
        from data import preview
        pv = preview(root / rel)
        assert pv["sheets"] and all(s["error"] is None for s in pv["sheets"])


def test_analyze_file_from_a_folder_with_user_prompt(tmp_path):
    folder = tmp_path / "mydata" / "sub"
    folder.mkdir(parents=True)
    (folder / "t.csv").write_text("city,sales\nHanoi,10\nHue,20\nHanoi,30\nDa Nang,40\n", encoding="utf-8")
    cfg = load_config(env={}, sandbox_mode="subprocess", step_timeout_s=10, hard_timeout_grace_s=6,
                      runs_dir=str(tmp_path / "runs"))
    llm = PathAwareLLM([
        "```python\ndf = load_data({DATA})\nprint(df.groupby('city').sales.sum())\n```",
        "```python\nfig = px.bar(df.groupby('city').sales.sum().reset_index(), x='city', y='sales', title='S')\n"
        "save_fig(fig, 'c1')\nfig = px.histogram(df, x='sales', title='H')\nsave_fig(fig, 'c2')\n```",
        "FINAL: done",
        REPORT,
    ])
    out = APP.analyze_file((tmp_path / "mydata").resolve(), "sub/t.csv", cfg, llm, "So sánh doanh số theo thành phố")
    assert out["error"] is None and out["result"]["user_prompt"] == "So sánh doanh số theo thành phố"
    assert "/mydata/sub/t.csv" in llm.path.replace("\\", "/")           # the folder itself is the sandbox's /data
    assert "ADDITIONAL REQUEST FROM THE USER" in llm.calls[0][1]["content"]
    assert "So sánh doanh số theo thành phố" in llm.calls[0][1]["content"]
    writer = llm.calls[-1][1]["content"]
    assert "USER REQUEST (answer it FIRST in section 7" in writer and "So sánh doanh số theo thành phố" in writer
    html = out["html_path"].read_text(encoding="utf-8").split("</head>", 1)[1]
    assert "Yêu cầu của bạn:" in html and "So sánh doanh số theo thành phố" in html


def test_page_has_folder_preview_and_prompt_widgets():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.text_input(key="folder_path").value == str(APP.DEFAULT_FOLDER)
    assert at.text_area(key="user_prompt").value == ""
    assert len(at.multiselect(key="picked_files").options) == 11
    assert any("Xem trước dữ liệu" in e.label for e in at.expander)
    at.text_input(key="folder_path").set_value(str(ROOT / "no_such_folder")).run()
    assert any("Không tìm thấy thư mục" in e.value for e in at.error)
