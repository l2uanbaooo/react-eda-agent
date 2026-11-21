"""open_mode.py: phase 1 = normal ReAct loop on the fixed EDA task (real subprocess
sandbox, scripted LLM); phase 2 = exactly one LLM call, no code run; grounding
check; report.py wraps it (judge text = agent text + CHART cards only)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import open_mode as OM  # noqa: E402
import prompts as P  # noqa: E402
import report as R  # noqa: E402
from config import load_config  # noqa: E402
from llm import ChatResult, LLMUnavailable  # noqa: E402

DATASETS = ROOT / "datasets"


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, num_predict=None, overrides=None):
        self.calls.append({"messages": messages, "num_predict": num_predict})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return ChatResult(text=r, model="scripted", prompt_tokens=900, completion_tokens=400,
                          duration_s=0.01, attempts=1, done_reason="stop")


def py(code):
    return f"Step.\n```python\n{code}\n```"


PHASE1 = [
    py("df = load_data(DATA)\nprint(df.shape)\nprint(df.isna().sum().to_dict())"),
    py("import plotly.express as px\nfig = px.histogram(df, x='age', title='Phân phối tuổi')\n"
       "fig.update_layout(xaxis_title='Tuổi', yaxis_title='Số hành khách')\nsave_fig(fig, 'age_hist')\n"
       "print(round(float(df['age'].mean()), 2))"),
    py("answer = {'key_findings': ['891 rows'], 'cleaning': [], 'figures': ['age_hist']}\nprint(answer)"),
    "FINAL: done",
]
REPORT = """```markdown
## 1. Tổng quan dataset
Tệp có 891 dòng và 15 cột.
## 2. Cấu trúc và kiểu dữ liệu
Có cột age kiểu số.
## 3. Chất lượng dữ liệu
Cột age thiếu 177 giá trị.
## 4. Thống kê mô tả và so sánh nhóm
Tuổi trung bình 29.7; một con số bịa 4242.5.
## 5. Quan hệ giữa các biến
Tương quan không phải nhân quả.
## 6. Biểu đồ
Biểu đồ Phân phối tuổi cho thấy đa số hành khách trẻ.
## 7. Kết luận và khuyến nghị
- 891 hành khách; **38.4%** sống sót.
```"""


def _cfg(tmp_path):
    return load_config(env={}, sandbox_mode="subprocess", step_timeout_s=10, hard_timeout_grace_s=6,
                       runs_dir=str(tmp_path / "runs"), datasets_dir=str(DATASETS))


def _phase1(box_path):
    return [r.replace("DATA", repr(box_path)) for r in PHASE1]


def test_open_mode_two_phases_and_report(tmp_path):
    cfg = _cfg(tmp_path)
    run_dir = tmp_path / "runs" / "open-test"
    OM.prepare_manifest(run_dir, cfg)
    data_abs = str((DATASETS / "real" / "titanic.csv").resolve())
    llm = ScriptedLLM(_phase1(data_abs) + [REPORT])
    res = OM.run_open(cfg, llm, "real/titanic.csv", run_dir)

    # phase 1: ordinary ReAct loop with the fixed EDA task and the open-mode step limit
    p1 = res["phase1"]
    assert p1["status"] == "final" and p1["max_steps"] == cfg.open_max_steps and p1["n_exec_errors"] == 0
    task_msg = llm.calls[0]["messages"][1]["content"]
    assert P.OPEN_EDA_QUESTION in task_msg and "DATA PROFILE" in task_msg

    # phase 2: exactly one more LLM call, the writer prompt, no code executed
    assert len(llm.calls) == len(PHASE1) + 1
    writer = llm.calls[-1]
    assert writer["num_predict"] == cfg.writer_num_predict
    user = writer["messages"][1]["content"]
    assert "## 1. Tổng quan dataset" in user and "(891, 15)" in user and "CHART: loại=histogram" in user
    p2 = res["phase2"]
    assert p2["llm_calls"] == 1 and p2["code_executed"] is False and p2["status"] == "ok"
    assert p2["sections_missing"] == [] and p2["prompt_chars"] <= OM.writer_input_budget(cfg)
    log = [json.loads(x) for x in (run_dir / res["log"]).read_text(encoding="utf-8").splitlines()]
    assert log[-1]["event"] == "phase2" and log[-1]["code_executed"] is False
    assert sum(e["event"] == "step" and "exec" in e for e in log) == 3      # only phase-1 code ran

    # grounding: the invented number is flagged, printed ones are not
    g = res["grounding"]
    assert "4242.5" in g["ungrounded_tokens"] and "891" not in g["ungrounded_tokens"]
    report_md = (run_dir / "open" / res["name"] / "report_agent.md").read_text(encoding="utf-8")
    assert report_md.startswith("## 1. Tổng quan dataset")                 # markdown fence removed

    # report.py: HTML for the demo, judge text = agent text + CHART card only
    out = R.build_open_report(run_dir, res["name"], "real/titanic.csv", DATASETS, tmp_path / "reports")
    judge = (out / "report_judge.md").read_text(encoding="utf-8")
    assert judge.index("CHART: loại=histogram; tiêu đề=Phân phối tuổi") < judge.index("## 7.")
    for leak in ("(tự động)", "Phụ lục", "qwen", "open-test", "Pha 2"):
        assert leak not in judge, leak
    page = (out / "report.html").read_text(encoding="utf-8")
    body = page.split("</head>", 1)[1]
    assert all(s in body for s in ("<h2>1. Tổng quan dataset</h2>", "<b>38.4%</b>", "8. Phụ lục",
                                   "MỘT lượt gọi LLM duy nhất, không thực thi code", "(tự động)"))
    assert body.count("Plotly.newPlot") == 1


def test_phase2_outage_is_reported(tmp_path):
    cfg = _cfg(tmp_path)
    run_dir = tmp_path / "runs" / "open-test"
    data_abs = str((DATASETS / "real" / "titanic.csv").resolve())
    llm = ScriptedLLM(_phase1(data_abs) + [LLMUnavailable("tunnel down")])
    res = OM.run_open(cfg, llm, "real/titanic.csv", run_dir)
    assert res["phase2"]["status"] == "llm_error" and res["grounding"] is None


def test_writer_input_is_cut_to_the_budget():
    cfg = load_config(env={})
    steps = [{"step": i, "code": "x = 1\n" * 200, "stdout": "y" * 20000} for i in range(1, 15)]
    msgs, info = OM.build_writer_messages(cfg, "big.csv", "p" * 20000, steps, {"a": "b" * 5000}, True, [])
    assert info["prompt_chars"] <= OM.writer_input_budget(cfg)
    assert info["steps_shortened"] and info["profile_shortened"] and info["steps_included"] == 14
    assert "[step 14] CODE:" in msgs[1]["content"]


def test_grounding_rules():
    src = "mean 29.699 rate 0.3838 count 891 total 1,234,567.5"
    g = OM.grounding("## 1. Tổng quan\nTuổi 29.7, tỉ lệ 38.4%, 891 dòng, 1,234,567.5 đồng, 77.7 sai.", src)
    assert g["numbers"] == 5 and g["ungrounded_tokens"] == ["77.7"]


def test_md_to_html_basics():
    h = R.md_to_html("## 3. Chất lượng\nDòng **đậm** và `code`.\n\n- a\n- b\n\n| x | y |\n|---|---|\n| 1 | 2 |\n<script>")
    assert "<h2>3. Chất lượng</h2>" in h and "<b>đậm</b>" in h and "<code>code</code>" in h
    assert "<ul><li>a</li><li>b</li></ul>" in h and "<td>1</td><td>2</td>" in h and "&lt;script&gt;" in h


# --------------------------------------------------------------------------
# open_guard (designed after seeing open-full-s42; default OFF)
# --------------------------------------------------------------------------
def _fig_code(name):
    return py(f"fig = px.histogram(df, x='fare', title='{name}')\nsave_fig(fig, '{name}')\nprint('saved {name}')")


def test_open_guard_is_off_by_default():
    cfg = load_config(env={})
    assert cfg.open_guard is False and (cfg.guard_min_ok_steps, cfg.guard_min_figures) == (4, 2)


def test_open_guard_refuses_early_final_and_hides_typed_answer(tmp_path):
    cfg = _cfg(tmp_path).replace(open_guard=True)
    run_dir = tmp_path / "runs" / "guard"
    OM.prepare_manifest(run_dir, cfg)
    data_abs = repr(str((DATASETS / "real" / "titanic.csv").resolve()))
    typed = py("answer = {'key_findings': ['4242 typed by hand'], 'cleaning': [], 'figures': []}\nprint(answer)")
    llm = ScriptedLLM([
        py(f"df = load_data({data_abs})\nprint(df.shape)"),
        typed,
        "FINAL: done",                                     # refused: 2 ok steps, 0 charts
        _fig_code("fare_a"), _fig_code("fare_b"),
        "FINAL: done now",                                 # accepted: 4 ok steps, 2 charts
        REPORT,
    ])
    res = OM.run_open(cfg, llm, "real/titanic.csv", run_dir)
    p1, p2 = res["phase1"], res["phase2"]
    assert p1["status"] == "final" and p1["n_final_refused"] == 1 and p1["n_exec_ok"] == 4 and p1["n_figures"] == 2
    refusal = llm.calls[3]["messages"][-1]["content"]
    assert refusal.startswith("FINAL refused by the harness") and "2 code steps" in refusal and "0 charts" in refusal
    writer = llm.calls[-1]["messages"][1]["content"]
    assert "YOUR SUMMARY" not in writer and "key_findings" not in writer and "4242" not in writer
    assert "code that set `answer` omitted" in writer and "CHARTS SAVED (read from the output folder" in writer
    assert writer.count("CHART: loại=histogram") == 2
    assert p2["status"] == "ok" and p2["answer_given_to_writer"] is False and p2["llm_calls"] == 1
    assert "4242.5" in res["grounding"]["ungrounded_tokens"]          # typed answer is not a source any more


def test_open_guard_unfinished_analysis_gets_no_report(tmp_path):
    cfg = _cfg(tmp_path).replace(open_guard=True, open_max_steps=3)
    run_dir = tmp_path / "runs" / "guard"
    OM.prepare_manifest(run_dir, cfg)
    data_abs = repr(str((DATASETS / "real" / "titanic.csv").resolve()))
    llm = ScriptedLLM([py(f"df = load_data({data_abs})\nprint(df.shape)"), "FINAL: a", "FINAL: b"])
    res = OM.run_open(cfg, llm, "real/titanic.csv", run_dir)
    assert res["phase1"]["status"] == "max_steps" and res["phase1"]["n_final_refused"] == 2
    assert len(llm.calls) == 3                                            # no writer call
    p2 = res["phase2"]
    assert p2["status"] == "incomplete" and p2["llm_calls"] == 0 and p2["sections_missing"] == list(range(1, 8))
    md = (run_dir / "open" / res["name"] / "report_agent.md").read_text(encoding="utf-8")
    assert md.startswith("# Phân tích chưa hoàn tất") and "max_steps" in md and "## 1." not in md
    out = R.build_open_report(run_dir, res["name"], "real/titanic.csv", DATASETS, tmp_path / "reports")
    judge = (out / "report_judge.md").read_text(encoding="utf-8")
    assert judge.startswith("# Phân tích chưa hoàn tất")


def test_cjk_flag():
    assert OM.cjk_flag("Tương quan không đồng nghĩa với因果")["cjk_chars"] == 2
    assert OM.cjk_flag("Dữ liệu đã được điền.")["cjk_flag"] is False


# --------------------------------------------------------------------------
# open_guard_lite: (2)-(4) without the FINAL block
# --------------------------------------------------------------------------
def test_open_guard_lite_accepts_early_final_but_hides_typed_answer(tmp_path):
    cfg = _cfg(tmp_path).replace(open_guard_lite=True)
    assert load_config(env={}).open_guard_lite is False
    run_dir = tmp_path / "runs" / "lite"
    OM.prepare_manifest(run_dir, cfg)
    data_abs = repr(str((DATASETS / "real" / "titanic.csv").resolve()))
    llm = ScriptedLLM([
        py(f"df = load_data({data_abs})\nprint(df.shape)"),
        py("answer = {'key_findings': ['4242 typed by hand'], 'cleaning': [], 'figures': ['ghost']}\nprint(answer)"),
        "FINAL: done",                                     # accepted at once: no FINAL block in lite
        REPORT,
    ])
    res = OM.run_open(cfg, llm, "real/titanic.csv", run_dir)
    p1, p2 = res["phase1"], res["phase2"]
    assert p1["status"] == "final" and p1["n_final_refused"] == 0 and p1["open_guard_lite"] is True
    assert len(llm.calls) == 4
    writer = llm.calls[-1]["messages"][1]["content"]
    assert "YOUR SUMMARY" not in writer and "4242" not in writer and "ghost" not in writer
    assert "(no chart was saved)" in writer
    assert p2["answer_given_to_writer"] is False and p2["status"] == "ok"


def test_open_guard_lite_unfinished_analysis_gets_no_report(tmp_path):
    cfg = _cfg(tmp_path).replace(open_guard_lite=True)
    run_dir = tmp_path / "runs" / "lite"
    OM.prepare_manifest(run_dir, cfg)
    bad = py("x = undefined_name + 1")
    llm = ScriptedLLM([bad] * 4)                            # retry_exhausted after 4 consecutive errors
    res = OM.run_open(cfg, llm, "real/titanic.csv", run_dir)
    assert res["phase1"]["status"] == "retry_exhausted"
    assert res["phase2"]["status"] == "incomplete" and res["phase2"]["llm_calls"] == 0 and len(llm.calls) == 4


# --------------------------------------------------------------------------
# report_writer_v2: code-action ledger, writer rules, grounding of 20.640 / 2.069e+05
# --------------------------------------------------------------------------
def test_code_actions_lists_only_what_the_code_did():
    steps = [{"step": 1, "code": "df = load_data(p)\nprint(df.shape)", "stdout": ""},
             {"step": 2, "code": "answer = {'key_findings': ['filled with median']}\ndf.fillna(0)", "stdout": ""},
             {"step": 3, "code": "print(df.describe())\nprint(df.groupby('a').mean())", "stdout": ""}]
    text = OM.code_actions(steps, 0)
    assert "Cleaning operations executed: none" in text and "NO data cleaning was applied" in text
    assert "describe (step 3)" in text and "groupby (step 3)" in text and "Charts saved: 0" in text
    assert "Correlations were NOT computed" in text
    steps.append({"step": 4, "code": "df['x'] = df['x'].fillna(1)\nprint(df.corr())", "stdout": ""})
    text = OM.code_actions(steps, 2)
    assert "fillna (step 4)" in text and "NO data cleaning" not in text and "Correlations were NOT" not in text


def test_writer_v2_prompt_and_flag(tmp_path):
    cfg = _cfg(tmp_path).replace(open_guard_lite=True, report_writer_v2=True)
    assert load_config(env={}).report_writer_v2 is False
    steps = [{"step": 1, "code": "print(df.shape)", "stdout": "(20640, 10)"}]
    msgs, info = OM.build_writer_messages(cfg, "a.csv", "PROFILE", steps, None, False, [])
    user = msgs[1]["content"]
    assert info["writer_v2"] is True and "CODE ACTIONS (found by the harness" in user
    assert "NO data cleaning was applied by code" in user and "kinh độ" in user and "WITHOUT thousands separators" in user
    assert "YOUR SUMMARY" not in user and all("{" + s + "}" not in user for s in P.REPORT_SLOTS)
    off = OM.build_writer_messages(_cfg(tmp_path).replace(open_guard_lite=True), "a.csv", "P", steps, None, False, [])
    assert "CODE ACTIONS" not in off[0][1]["content"] and off[1]["writer_v2"] is False


def test_grounding_understands_thousand_dots_and_scientific_notation():
    src = "n 20640 rows; max 39320; mean 2.069e+05; max 3.568e+04"
    g = OM.grounding("## 1. x\nCó 20.640 dòng, giá trị lớn nhất 39.320, trung bình 206.900, tối đa 35.680, sai 77.123.", src)
    assert g["ungrounded_tokens"] == ["77.123"]
    assert OM.grounding("## 1. x\nGiá 2.069e+05", src)["ungrounded"] == 0
