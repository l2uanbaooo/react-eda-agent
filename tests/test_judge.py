"""eval/judge.py: prompt files, score sheet, Qwen judging with a scripted LLM,
blind analysis gate, comparison with the fact-check."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))
import judge as J  # noqa: E402
from llm import ChatResult  # noqa: E402

GOOD = '{"c1": 4, "c2": 3, "c3": 3, "c4": 4, "c5": 2, "c6": 3, "comment": "ok"}'


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, num_predict=None, overrides=None):
        self.calls.append(messages)
        return ChatResult(self.replies.pop(0), "scripted", 10, 10, 0.01, 1, "stop")


def _fake_runs(tmp_path):
    for run, name in J.all_reports():
        d = tmp_path / "_reports" / run / name
        d.mkdir(parents=True)
        (d / "report_judge.md").write_text(f"## 1. Tổng quan dataset\nBáo cáo {run} {name} {{braces}}\n", encoding="utf-8")
    return tmp_path


def test_sets_and_human_sample():
    assert len(J.all_reports()) == 11
    assert J.HUMAN == ["synthetic_eu_sales_csv", "synthetic_sales_csv", "synthetic_transactions_parquet"]
    rows = J.sheet_rows()
    assert sum(r[2] == "chatgpt" and r[1] == J.LITE for r in rows) == 10      # 5 reports x 2
    assert sum(r[2] == "chatgpt" and r[1] == J.FULL for r in rows) == 6       # 6 reports x 1
    assert sum(r[2] == "human" for r in rows) == 3


def test_parse_judge_reply():
    s, err = J.parse_judge_reply("Here:\n```json\n" + GOOD + "\n```")
    assert err is None and s["c5"] == 2 and s["comment"] == "ok"
    assert J.parse_judge_reply('{"c1": 6, "c2": 3, "c3": 3, "c4": 4, "c5": 2, "c6": 3}')[1].startswith("c1")
    assert J.parse_judge_reply("no json")[0] is None


def test_prepare_prompts_and_sheet(tmp_path):
    runs = _fake_runs(tmp_path / "runs")
    paths = J.build_prompts(runs, tmp_path / "prompts")
    assert len(paths) == 11 and paths[0].name == "open-lite-s42_synthetic_eu_sales_csv.txt"
    text = paths[0].read_text(encoding="utf-8")
    assert "{report}" not in text and "Báo cáo open-lite-s42 synthetic_eu_sales_csv {braces}" in text
    assert text.startswith("You are grading an exploratory data analysis")
    sheet = J.make_sheet(tmp_path / "s.xlsx")
    from openpyxl import load_workbook
    wb = load_workbook(sheet)
    wb["scores"].cell(row=2, column=5, value=4)
    wb.save(sheet)
    with pytest.raises(FileExistsError):
        J.make_sheet(sheet)                                   # manual scores are never overwritten


def test_qwen_run_retries_once_is_resumable_and_prints_no_scores(tmp_path):
    runs = _fake_runs(tmp_path / "runs")
    from config import load_config
    cfg = load_config(env={})
    llm = ScriptedLLM(["not json", GOOD] + [GOOD] * 21)       # first judgement: 1 retry
    out = tmp_path / "q.json"
    logged = []
    d = J.run_qwen(cfg, llm, runs, 2, out, log=logged.append)
    assert len(d["results"]) == 22 and all(e["scores"] for e in d["results"].values())
    first = d["results"]["open-lite-s42_synthetic_eu_sales_csv#1"]
    assert len(first["attempts"]) == 2 and first["attempts"][0]["error"].startswith("no JSON")
    assert all("c1" not in line for line in logged)            # scores are not printed
    assert d["meta"]["judge_model"] == "qwen2.5:14b-instruct" and d["meta"]["temperature"] == 0.0
    n = len(llm.calls)
    J.run_qwen(cfg, llm, runs, 2, out, log=logged.append)      # resumable: nothing redone
    assert len(llm.calls) == n


def test_analyze_needs_human_scores_then_compares_with_factcheck():
    fc = J.factcheck()
    assert fc["open-full-s42_synthetic_sales_csv"]["wrong"] == 6 and fc["open-lite-s42_synthetic_sales_csv"]["wrong"] == 5
    assert sum(v["claims"] for k, v in fc.items() if k.startswith(J.FULL)) == 58
    assert sum(v["claims"] for k, v in fc.items() if k.startswith(J.LITE)) == 43
    rows = [{"report_id": r[0], "set": r[1], "judge": r[2], "repeat": r[3], "filled": False} for r in J.sheet_rows()]
    with pytest.raises(PermissionError):
        J.analyze(rows, {}, fc)
    for r in rows:                                             # scores fall with the error share
        share = fc[r["report_id"]]["wrong_share"]
        v = 5 if share < 0.2 else 3 if share < 0.4 else 1
        r.update({c: v for c in J.CRITERIA}, filled=True)
    qwen = {"results": {f"{r[0]}#{k}": {"report_id": r[0], "scores": {c: 3 for c in J.CRITERIA}}
                        for r in J.sheet_rows() if r[2] == "chatgpt" for k in (1, 2)}}
    a = J.analyze(rows, qwen, fc)
    assert a["sets"][J.LITE]["chatgpt_repeat_agreement"]["exact"] == 1.0
    assert a["sets"][J.FULL]["spearman_chatgpt_total_vs_wrong_share"] < 0
    assert a["human_vs"]["chatgpt"]["n"] == 3
    md = J.to_markdown(a)
    assert "## open-lite-s42" in md and "## open-full-s42" in md and "Biểu đồ ma" in md
