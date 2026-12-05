"""app.py: upload handling (save_upload + analyze_file, as the page does) end to end with a scripted LLM
(subprocess sandbox): it must call exactly open_mode.run_open + report.build_open_report."""
import json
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
    folder, fname = APP.save_upload("my sales.csv", data, Path(cfg.runs_dir) / "_uploads")
    out = APP.analyze_file(folder, fname, cfg, llm)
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
    # warning always shown; the measured 16% only for the evaluated model, exact wording
    assert APP.demo_warning("qwen2.5-coder:14b") == ("Báo cáo do model 14B viết; khoảng 16% khẳng định có thể sai, "
                                                     "hãy kiểm tra số liệu trước khi dùng.")
    model = at.selectbox(key="model").value
    assert any(w.value == APP.demo_warning(model) for w in at.warning)
    at.selectbox(key="model").set_value("qwen3.6:35b-a3b-coding").run()
    assert not at.exception
    shown = [w.value for w in at.warning if "Báo cáo do model" in w.value]
    assert shown == [APP.demo_warning("qwen3.6:35b-a3b-coding")] and "chưa đo" in shown[0]


def test_demo_warning_names_the_model_and_never_reuses_the_14b_figure():
    for m in ("qwen3.6:35b-a3b-coding", "qwen3.5:9b", "llama3.1:8b"):
        w = APP.demo_warning(m)
        assert m in w and "chưa đo" in w and "14B viết" not in w


def test_token_limits_only_change_thinking_models_and_keep_prompt_room():
    cfg = load_config(env={})
    assert (cfg.num_predict, cfg.num_ctx) == (1024, 8192)          # evaluated defaults untouched
    assert APP.token_limits(cfg, "qwen2.5-coder:14b") == {"num_predict": 1024, "num_ctx": 8192}
    assert APP.token_limits(cfg, "llama3.1:8b") == {"num_predict": 1024, "num_ctx": 8192}
    q = APP.token_limits(cfg, "qwen3.6:35b-a3b-coding")
    assert q == {"num_predict": 4096, "num_ctx": 11264}
    assert cfg.replace(**q).prompt_char_budget() == cfg.prompt_char_budget()   # phase-1 prompt room unchanged
    big = cfg.replace(num_predict=6000)
    assert APP.token_limits(big, "qwen3.6:27b") == {"num_predict": 6000, "num_ctx": 8192}   # never lowered


def test_demo_enables_all_post_hoc_flags_and_checks_pandas():
    assert APP.DEMO_OVERRIDES == {"open_guard_lite": True, "open_guard": False, "error_hint_v2": True, "open_guard_v2": True,
                                  "report_writer_v2": True, "data_guard": True}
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
    assert at.text_area(key="user_prompt").value.startswith("- ")      # auto-filled from the first file
    assert len(at.multiselect(key="picked_files").options) == 11
    assert any("Xem trước dữ liệu" in e.label for e in at.expander)
    at.text_input(key="folder_path").set_value(str(ROOT / "no_such_folder")).run()
    assert any("Không tìm thấy thư mục" in e.value for e in at.error)


def test_progress_line_and_timing_rows():
    step = {"event": "step", "step": 3, "kind": "code",
            "llm": {"duration_s": 12.0, "completion_tokens": 150, "eval_s": 10.0},
            "exec": {"ok": False, "timed_out": True, "duration_s": 60.0}}
    line = APP.progress_line(step, 95.4)
    assert "bước 3" in line and "15.0 token/s" in line and "quá thời gian" in line and "95s" in line
    assert "Pha 2" in APP.progress_line({"event": "phase2_start"}, 1)
    assert APP.progress_line({"event": "exec"}, 1) is None
    t = {"total_s": 200.0, "phase1": {"llm_calls": 5, "llm_s": 150.0, "code_s": 2.0, "prompt_tokens": 9000,
                                      "completion_tokens": 1500, "code_timeouts": 0, "gen_tok_s": 12.5,
                                      "prompt_tok_s": 300.0, "speed_source": "server"},
         "phase2": {"llm_s": 45.0, "completion_tokens": 700, "gen_tok_s": 15.6}}
    rows = APP.timing_rows(t)
    assert [r["Giây"] for r in rows] == [150.0, 2.0, 45.0, 200.0] and rows[0]["Token/s"] == 12.5


def test_sidebar_model_and_time_settings():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.selectbox(key="model").value == "qwen2.5-coder:14b"
    assert at.number_input(key="max_steps").value == 20 and at.number_input(key="time_budget_min").value == 0
    at.selectbox(key="model").set_value("qwen3.5:9b").run()
    assert any("không so được trực tiếp" in i.value for i in at.info)
    at.selectbox(key="model").set_value(APP.OTHER_MODEL).run()
    assert not at.exception and at.text_input(key="model_custom") is not None


def test_preview_has_quick_statistics(tmp_path):
    from data import preview
    p = tmp_path / "s.csv"
    p.write_text("a,b,c\n1,x,2.5\n2,y,\n1,x,2.5\n", encoding="utf-8")
    sh = preview(p)["sheets"][0]
    assert list(sh["stats"].index) == ["a", "c"] and sh["stats"].loc["a", "max"] == 2
    assert sh["duplicates"] == 1 and {c["name"]: c["unique"] for c in sh["columns"]} == {"a": 2, "b": 2, "c": 1}


def test_progress_line_reports_data_warnings():
    rec = {"event": "step", "step": 5, "kind": "code", "llm": {"duration_s": 3.0, "completion_tokens": 30},
           "exec": {"ok": True, "duration_s": 0.2, "data_warnings": ["a", "b", "c"]}}
    assert "3 cột bị hỏng khi đổi kiểu" in APP.progress_line(rec, 10)


def test_sidebar_preselects_the_model_set_by_env(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("EDA_MODEL", "qwen3.6:35b-a3b")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception and at.selectbox(key="model").value == "qwen3.6:35b-a3b"
    monkeypatch.setenv("EDA_MODEL", "qwen3.6:35b-a3b-q8_0")              # a tag not in the list is added first
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert at.selectbox(key="model").value == "qwen3.6:35b-a3b-q8_0"


def test_suggest_prompt_uses_the_real_columns(tmp_path):
    from data import preview
    p = tmp_path / "sales.csv"
    rows = ["order_id,order_date,region,product,revenue,cost"]
    rows += [f"{i},2024-0{i % 9 + 1}-01,{'NSEW'[i % 4]},{'ab'[i % 2]},{100 + i},{50 + i % 7}" for i in range(40)]
    rows.append("99,2024-01-01,N,a,,50")
    p.write_text("\n".join(rows), encoding="utf-8")
    text = APP.suggest_prompt(preview(p))
    assert "revenue" in text and "region" in text and "order_date" in text
    assert "order_id" not in text                                          # identifiers are not analysed
    assert "giá trị thiếu" in text and "biểu đồ đường" in text and "Tương quan" in text
    assert len(text) <= APP.open_mode.MAX_USER_PROMPT
    assert APP.suggest_prompt(None) == "" and APP.suggest_prompt({"sheets": [{"error": "x"}]}) == ""


def test_autofill_never_overwrites_user_text():
    state = {}
    APP.autofill_prompt(state, ("a",), "gợi ý A")
    assert state["user_prompt"] == "gợi ý A"
    APP.autofill_prompt(state, ("b",), "gợi ý B")                       # untouched suggestion follows the file
    assert state["user_prompt"] == "gợi ý B"
    state["user_prompt"] = "yêu cầu của tôi"
    APP.autofill_prompt(state, ("c",), "gợi ý C")
    assert state["user_prompt"] == "yêu cầu của tôi"
    state["user_prompt"] = ""
    APP.autofill_prompt(state, ("c",), "gợi ý C")                       # same files: a cleared box stays empty
    assert state["user_prompt"] == ""


def test_page_autofills_prompt_and_keeps_typed_text():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    first = at.text_area(key="user_prompt").value
    assert first and not at.exception
    other = at.multiselect(key="picked_files").options[3]
    at.multiselect(key="picked_files").set_value([other]).run()
    assert at.text_area(key="user_prompt").value not in ("", first)
    at.text_area(key="user_prompt").set_value("Chỉ đếm số dòng").run()
    at.multiselect(key="picked_files").set_value([at.multiselect(key="picked_files").options[0]]).run()
    assert at.text_area(key="user_prompt").value == "Chỉ đếm số dòng"
    at.button(key="reset_prompt").click().run()
    assert at.text_area(key="user_prompt").value == first


def test_suggest_prompt_on_the_demo_files():
    from data import preview
    d = APP.DEFAULT_FOLDER
    eu = APP.suggest_prompt(preview(d / "01_ban_hang/eu_sales.csv"))     # 01.01.2024 dates, decimal commas
    assert "revenue_eur (tổng" in eu and "theo date" in eu and "dạng chữ" not in eu
    hr = APP.suggest_prompt(preview(d / "02_nhan_su/hr.xlsx"))           # README sheet is skipped
    assert 'sheet "employees"' in hr and "monthly_salary_usd (tổng" in hr and "emp_id" not in hr
    clinic = APP.suggest_prompt(preview(d / "03_y_te/clinic_messy.xlsx"))
    assert "age, cost_vnd là số nhưng lưu dạng chữ" in clinic
    tips = APP.suggest_prompt(preview(d / "07_du_lieu_thuc/tips.csv"))   # "day" holds Thu/Fri: not a date
    assert "Xu hướng" not in tips and "total_bill (tổng" in tips
    house = APP.suggest_prompt(preview(d / "07_du_lieu_thuc/california_housing.csv"))
    assert "median_house_value (tổng" in house and "longitude" not in house


def test_sandbox_image_uses_the_demo_image_only_when_built_and_docker():
    cfg = load_config(env={}, sandbox_mode="docker")
    assert APP.sandbox_image(cfg, exists=lambda img: True) == "eda-sandbox:1.1-stats"
    assert APP.sandbox_image(cfg, exists=lambda img: False) == "eda-sandbox:1.1"      # not built: evaluated image
    sub = load_config(env={}, sandbox_mode="subprocess")
    assert APP.sandbox_image(sub, exists=lambda img: True) == sub.docker_image


# --------------------------------------------------------------------------
# quick question (evaluated agent loop) and files written to /output
# --------------------------------------------------------------------------
def test_ask_question_uses_the_evaluated_loop_and_offers_exported_files(tmp_path):
    import prompts as P
    cfg = load_config(env={}, sandbox_mode="subprocess", step_timeout_s=10, hard_timeout_grace_s=6,
                      runs_dir=str(tmp_path / "runs"))
    llm = PathAwareLLM([
        "```python\ndf = load_data({DATA})\nm = df.groupby('city')['sales'].mean().round(1).to_dict()\n"
        "df.to_csv(OUTPUT_DIR + '/clean.csv', index=False)\n"
        "save_fig(px.bar(df, x='city', y='sales'), 'by_city')\nanswer = m\nprint(answer)\n```",
        "FINAL: Hanoi averages 20.0.",
        "FINAL: Hanoi averages 20.0.",                    # a second FINAL if the self-check asks for one
    ])
    folder, fname = APP.save_upload("s.csv", b"city,sales\nHanoi,10\nHue,20\nHanoi,30\n", Path(cfg.runs_dir) / "_uploads")
    out = APP.ask_question(folder, fname, cfg, llm, "  Trung bình sales theo city?  ")
    assert out["status"] == "final" and out["answer_found"]
    assert out["answer"] == {"Hanoi": 20.0, "Hue": 20.0} and out["question"] == "Trung bình sales theo city?"
    assert out["run_dir"].name.startswith("ask-") and out["log_path"].is_file()
    # same system prompt as the evaluated agent; the answer format is the CLI default; no demo flags
    assert llm.calls[0][0]["content"] == P.system_prompt(cfg.sandbox_default_sheet)
    assert APP.QUICK_ANSWER_FORMAT in llm.calls[0][1]["content"]
    man = json.loads((out["run_dir"] / "manifest.json").read_text(encoding="utf-8"))
    assert "open_guard_lite" not in json.dumps({k: v for k, v in man.items() if v is True})
    names = [p.name for p in APP.output_files(out["out_dir"])]
    assert names == ["by_city.html", "clean.csv"]                  # chart once (.html), its .json twin skipped
    with pytest.raises(APP.UploadError):
        APP.ask_question(folder, fname, cfg, llm, "   ")


def test_output_files_skips_links_big_files_and_missing_dirs(tmp_path):
    assert APP.output_files(None) == [] and APP.output_files(tmp_path / "nope") == []
    (tmp_path / "a.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "t.xlsx").write_bytes(b"PK")
    (tmp_path / "fig.json").write_text("{}", encoding="utf-8")       # no .html twin: kept
    outside = tmp_path.parent / f"{tmp_path.name}_secret.txt"
    outside.write_text("secret", encoding="utf-8")
    try:
        (tmp_path / "link.txt").symlink_to(outside)
    except OSError:
        pass                                                          # no symlink rights on this machine
    assert [p.relative_to(tmp_path).as_posix() for p in APP.output_files(tmp_path)] == ["a.csv", "fig.json", "sub/t.xlsx"]


def test_mode_switch_shows_the_question_box():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception and at.radio(key="mode").value == APP.MODE_REPORT
    at.radio(key="mode").set_value(APP.MODE_ASK).run()
    assert not at.exception
    assert at.text_area(key="ask_question") is not None
    assert [b.label for b in at.button if b.label == "Hỏi"] == ["Hỏi"]
    assert not [b for b in at.button if b.label == "Phân tích"]


def test_answer_table_only_for_flat_records():
    recs = [{"sex": "female", "rate": 0.97}, {"sex": "male", "rate": 0.19}]
    assert APP.answer_table(recs) == recs
    assert APP.answer_table({"a": 1, "b": 2.5}) == [{"mục": "a", "giá trị": 1}, {"mục": "b", "giá trị": 2.5}]
    for other in (5, "x", {"a": 1}, {"a": [1, 2], "b": 1}, [1, 2], [{"a": {"b": 1}}], []):
        assert APP.answer_table(other) is None


# --------------------------------------------------------------------------
# chat mode (app side; chat.py itself: tests/test_chat.py)
# --------------------------------------------------------------------------
def test_chat_seed_uses_report_and_quick_answers_of_the_same_file(tmp_path):
    md = tmp_path / "r.md"
    md.write_text("## 1. Tổng quan\nx\n## 7. Kết luận\nDoanh thu   tăng 12%.\n", encoding="utf-8")
    state = {"results": [{"file": "a.csv", "report_md_path": md}, {"file": "b.csv", "report_md_path": md}],
             "ask_results": [{"file": "a.csv", "status": "final", "question": "q2", "final_text": "t2",
                              "answer_found": True, "answer": {"n": 2}},
                             {"file": "a.csv", "status": "max_steps", "question": "bad", "final_text": "",
                              "answer_found": False, "answer": None}]}
    seed = APP.chat_seed(state, "a.csv")
    assert seed[0] == ("(báo cáo EDA tự động của file này: phát hiện chính)", "Kết luận Doanh thu tăng 12%.")
    assert seed[1] == ("q2", 't2 | answer = {"n": 2}') and len(seed) == 2
    assert APP.chat_seed({}, "a.csv") == []
    st = {}
    APP.go_chat(st)
    assert st["mode"] == APP.MODE_CHAT


def test_chat_mode_shows_the_chat_box_and_turns_the_flag_on_only_there():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.radio(key="mode").set_value(APP.MODE_CHAT).run()
    assert not at.exception
    assert len(at.chat_input) == 1 and [b.label for b in at.button if b.label == "Phiên mới"] == ["Phiên mới"]
    assert APP.CHAT_OVERRIDES == {"chat_mode": True} and "chat_mode" not in APP.DEMO_OVERRIDES


def test_autofill_refills_after_the_widget_key_was_dropped():
    state = {}
    APP.autofill_prompt(state, ("a",), "gợi ý")
    state.pop("user_prompt")                                     # box not drawn for one run (chat mode)
    APP.autofill_prompt(state, ("a",), "gợi ý")
    assert state["user_prompt"] == "gợi ý"
    state["user_prompt"] = ""                                    # the user cleared it on purpose: keep it empty
    APP.autofill_prompt(state, ("a",), "gợi ý")
    assert state["user_prompt"] == ""
