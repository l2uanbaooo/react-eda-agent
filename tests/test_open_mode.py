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
