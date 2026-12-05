"""chat.py: several messages on ONE sandbox session with a scripted LLM (subprocess sandbox, no network)."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chat as C  # noqa: E402
import prompts as P  # noqa: E402
from config import load_config  # noqa: E402
from llm import ChatResult  # noqa: E402


class Scripted:
    """Replies in order; {DATA} = the DATA FILE path of the prompt. `hook(i)` runs before reply i."""

    def __init__(self, replies, hook=None):
        self.replies, self.calls, self.hook = list(replies), [], hook

    def chat(self, messages, num_predict=None, overrides=None):
        self.calls.append(messages)
        if self.hook:
            self.hook(len(self.calls))
        path = re.search(r"^DATA FILE: (.+)$", messages[1]["content"], re.M).group(1).strip()
        return ChatResult(self.replies.pop(0).replace("{DATA}", repr(path)), "scripted", 10, 10, 0.01, 1, "stop")


def code(src):
    return f"Doing it.\n```python\n{src}\n```"


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "s.csv").write_text("city,sales\nHanoi,10\nHue,\nHanoi,30\nHue,40\n", encoding="utf-8")
    return d


def make_cfg(tmp_path, **kw):
    return load_config(env={}, sandbox_mode="subprocess", step_timeout_s=10, hard_timeout_grace_s=6,
                       runs_dir=str(tmp_path / "runs"), chat_mode=True, **kw)


def test_flag_is_off_by_default_and_required(tmp_path, folder):
    assert load_config(env={}).chat_mode is False
    with pytest.raises(ValueError):
        C.ChatSession(load_config(env={}, runs_dir=str(tmp_path)), Scripted([]), folder, "s.csv")


def test_variables_survive_between_messages_and_context_is_compact(tmp_path, folder):
    llm = Scripted([
        code("df = load_data({DATA})\ndf_clean = df.dropna()\nanswer = len(df_clean)\nprint(answer)"),
        "FINAL: Còn 3 dòng sau khi bỏ dòng thiếu.",
        code("print(df_clean.groupby('city')['sales'].sum().to_dict())\n"
             "save_fig(px.bar(df_clean, x='city', y='sales'), 'sales_by_city')\n"
             "df_clean.to_csv(OUTPUT_DIR + '/clean.csv', index=False)\n"
             "answer = df_clean.groupby('city')['sales'].sum().to_dict()"),
        "FINAL: Tổng sales: Hanoi 40.0, Hue 40.0; tỉ lệ 99.5%.",
    ])
    s = C.ChatSession(make_cfg(tmp_path), llm, folder, "s.csv").start()
    try:
        t1 = s.ask("Bỏ các dòng thiếu, còn bao nhiêu dòng?")
        assert t1.status == "final" and t1.answer == 3
        t2 = s.ask("Tổng sales theo city của dữ liệu vừa làm sạch, vẽ biểu đồ và lưu file")
        assert t2.status == "final" and t2.n_exec_errors == 0               # df_clean still in memory
        assert t2.answer == {"Hanoi": 40.0, "Hue": 40.0}
        first, second = llm.calls[0][1]["content"], llm.calls[2][1]["content"]
        assert llm.calls[0][0]["content"] == P.system_prompt("first")       # the evaluated system prompt
        assert "DATA PROFILE" in first and "DATA PROFILE" not in second     # profile only with message 1
        assert "EARLIER MESSAGES: none." in first and "VARIABLES IN MEMORY: none yet" in first
        assert "Q1: Bỏ các dòng thiếu" in second and "A1: Còn 3 dòng" in second and "answer = 3" in second
        assert re.search(r"- df_clean: DataFrame 3x2, columns: \['city', 'sales'\]", second)
        assert "- df: DataFrame 4x2" in second and "load_data:" not in second and "pd:" not in second
        assert [p.name for p in t2.figures] == ["sales_by_city.json"] and [p.name for p in t2.files] == ["clean.csv"]
        assert t1.figures == [] and t1.files == []
        assert [n for n, _, _ in t1.tables] == ["df", "df_clean"] and t2.tables == []     # new frames only
        cols, data = t1.tables[1][2]["columns"], t1.tables[1][2]["data"]
        assert cols == ["city", "sales"] and len(data) == 3 and data[0] == ["Hanoi", 10.0]
        # numbers check: 40.0 was printed, 99.5% was not
        assert t2.grounding["ungrounded_tokens"] == ["99.5%"]
        html, n = C.highlight_html(t2.final_text, t2.grounding["ungrounded_tokens"])
        assert n == 1 and "<mark" in html and "40.0" in html
        assert (s.run_dir / "logs" / "turn01.jsonl").is_file() and (s.run_dir / "logs" / "turn02.jsonl").is_file()
        import notebook
        nb = notebook.build_chat_notebook([(t.message, t.log_path) for t in s.turns], folder, "s.csv")
        md = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"]
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        assert md[1].startswith("## Câu 1") and any(m.startswith("## Câu 2") for m in md)
        assert len(code_cells) == 3 and "df_clean = df.dropna()" in code_cells[1]       # setup + one per message
        assert "df_clean.groupby" in code_cells[2] and "OUTPUT_DIR + '/clean.csv'" in code_cells[2]
    finally:
        s.close()
    assert s.id not in [x.id for x in C.open_sessions()]


def test_stop_ends_the_message_and_the_session(tmp_path, folder):
    holder = {}
    llm = Scripted([code("df = load_data({DATA})\nprint(len(df))"), "FINAL: never used"],
                   hook=lambda i: holder["s"].stop() if i == 2 else None)
    s = C.ChatSession(make_cfg(tmp_path), llm, folder, "s.csv").start()
    holder["s"] = s
    t = s.ask("Có bao nhiêu dòng?")
    assert t.status == "stopped" and s.closed and s.id not in [x.id for x in C.open_sessions()]
    assert "dừng" in t.short_answer()
    with pytest.raises(RuntimeError):
        s.ask("tiếp")


def test_async_message_and_idle_reaper(tmp_path, folder):
    now = [1000.0]
    llm = Scripted([code("answer = 1\nprint(answer)"), "FINAL: 1"])
    s = C.ChatSession(make_cfg(tmp_path, chat_idle_minutes=1.0), llm, folder, "s.csv", clock=lambda: now[0]).start()
    try:
        s.ask_async("một?").join(timeout=60)
        assert s.turns[-1].status == "final" and not s.is_running()
        now[0] += 30
        assert C.reap_idle() == [] and not s.closed                         # 30 s idle < 1 min
        now[0] += 31
        assert C.reap_idle() == [s.id] and s.closed
    finally:
        s.close()


def test_history_trim_keeps_newest_and_marks_seed():
    h = [(f"q{i}", "a" * 200, True) for i in range(30)]
    kept = C.trim_history(h, max_chars=1000)
    assert kept[-1][0] == "q29" and len(kept) < 30
    text = P.chat_question(3, "tiếp", [("báo cáo EDA", "tóm tắt", False)], [])
    assert "[from a separate earlier run: its variables are NOT in memory]" in text


def test_parse_variables_ignores_noise():
    assert C.parse_variables("hello\n" + C.VARS_MARK + '[["df", "DataFrame 2x2"]]\n') == ["df: DataFrame 2x2"]
    assert C.parse_variables("no marker") == [] and C.parse_variables(C.VARS_MARK + "{bad") == []


def test_stop_does_not_wait_for_a_slow_llm_call():
    import threading
    import time
    started, release = threading.Event(), threading.Event()

    class Slow:
        def chat(self, messages, num_predict=None, overrides=None):
            started.set()
            release.wait(30)
            return "late"
    stop = threading.Event()
    llm = C.StoppableLLM(Slow(), stop)
    threading.Timer(0.3, stop.set).start()
    t0 = time.monotonic()
    with pytest.raises(C.StopRequested):
        llm.chat([{"role": "user", "content": "x"}])
    assert started.is_set() and time.monotonic() - t0 < 5
    release.set()
    ok = C.StoppableLLM(type("Fast", (), {"chat": lambda self, m, num_predict=None, overrides=None: "hi"})(),
                        threading.Event())
    assert ok.chat([]) == "hi"


def test_changed_frames_and_table_parsing():
    before = ["df: DataFrame 4x2, columns: ['a', 'b']", "x: int = 1"]
    after = ["df: DataFrame 4x3, columns: ['a', 'b', 'c']", "x: int = 2", "m: DataFrame 2x2, columns: ['k', 'v']",
             "s: Series, length 4"]
    assert C.changed_frames(before, after) == [("df", "DataFrame 4x3, columns: ['a', 'b', 'c']"),
                                               ("m", "DataFrame 2x2, columns: ['k', 'v']")]
    assert C.changed_frames(after, after) == []
    assert C.parse_table(C.TABLE_MARK + '{"columns":["a"],"index":[0],"data":[[1]]}') == {"columns": ["a"], "data": [[1]]}
    assert C.parse_table("nothing") is None and C.parse_table(C.TABLE_MARK + "{") is None
