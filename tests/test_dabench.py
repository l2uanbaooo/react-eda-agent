"""eval/dabench: pinned download check, pre-registered sample, task text, answer extraction,
the official InfiAgent scoring, and one resumable run with a scripted LLM (no network, no real LLM)."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "eval", ROOT / "eval" / "dabench"):
    sys.path.insert(0, str(p))

from config import load_config  # noqa: E402
from llm import ChatResult  # noqa: E402

import dabench as D  # noqa: E402
import fetch as F  # noqa: E402
import run_dabench as RD  # noqa: E402

REAL = ROOT / "datasets" / D.DATA_REL
needs_real = pytest.mark.skipif(not (REAL / "da-dev-questions.jsonl").exists(),
                                reason="DABench not downloaded (run eval/dabench/fetch.py)")


# --------------------------------------------------------------------------
# Official scoring and extraction
# --------------------------------------------------------------------------
def test_is_equal_is_the_official_rule():
    assert D.is_equal("34.65", "34.65") and D.is_equal("0.2", "0.20") and D.is_equal("3", "3.0")
    assert not D.is_equal("34.654", "34.65")                      # no extra tolerance
    assert D.is_equal("linear", "linear") and not D.is_equal("Linear", "linear")
    assert not D.is_equal(None, "1")


def test_extraction_order_and_no_answer_without_final():
    assert D.extract_answers("final", True, {"@mean_fare": 34.65, "n": 3}, "") == \
        ({"mean_fare": "34.65", "n": "3"}, "answer_dict")
    assert D.extract_answers("final", True, "@a[1] @b[x y]", "") == ({"a": "1", "b": "x y"}, "answer_text")
    assert D.extract_answers("final", False, None, "Done: @a[0.21]") == ({"a": "0.21"}, "final_text")
    assert D.extract_answers("final", True, 5, "no tags") == ({}, "none")
    assert D.extract_answers("max_steps", True, {"a": "1"}, "@a[1]") == ({}, "none")


def test_score_question_uses_label_names_only_and_classifies_errors():
    label = {"r": "0.99", "kind": "linear"}
    assert D.score_question({"r": "0.99", "kind": "linear", "p": "0.0"}, label)["correct"]   # extra name ignored
    s = D.score_question({"r": "0.99"}, label)
    assert not s["correct"] and s["error"] == "missing_name" and s["n_sub_correct"] == 1
    assert D.score_question({"r": "0.5", "kind": "linear"}, label)["error"] == "wrong_value"
    assert D.score_question({}, label)["error"] == "no_answer"


# --------------------------------------------------------------------------
# Sample and task text
# --------------------------------------------------------------------------
def test_allocation_is_proportional_largest_remainder():
    assert D.allocation({"easy": 82, "medium": 87, "hard": 88}, 100) == {"easy": 32, "medium": 34, "hard": 34}
    assert sum(D.allocation({"easy": 1, "medium": 1, "hard": 1}, 2).values()) == 2


@needs_real
def test_registered_sample_is_reproducible_and_pinned():
    questions, labels = D.load_bench(ROOT / "datasets")
    sample = D.load_sample()
    assert D.stratified_sample(questions) == sample["ids"] and len(sample["ids"]) == 100
    assert sample["per_level"] == {"easy": 32, "medium": 34, "hard": 34}
    assert sample["questions_sha256"] == D.questions_sha256(ROOT / "datasets")
    assert F.verify() == []                                       # local copy = the pinned files
    assert set(labels) == set(questions)


@needs_real
def test_task_text_keeps_the_benchmark_and_leaks_no_answer():
    questions, labels = D.load_bench(ROOT / "datasets")
    spec = D.to_spec(questions[0])
    assert spec.task_id == "DAB_000" and spec.data_rel.endswith("da-dev-tables/test_ave.csv")
    assert spec.question.startswith(questions[0]["question"]) and "Constraints:" in spec.question
    assert spec.answer_format.endswith(questions[0]["format"].strip())
    values = {v.strip().lower() for lab in labels.values() for v in lab.values()}
    names = {n for lab in labels.values() for n in lab}
    assert not ({"1.23", "some text"} & values) and not ({"name_a", "name_b"} & names)


def test_verify_detects_missing_and_changed_files(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    good = {"a.txt": hashlib.sha256(b"x").hexdigest(), "b.txt": "0" * 64}
    assert F.verify(tmp_path, good) == ["missing: b.txt"]
    (tmp_path / "a.txt").write_text("y", encoding="utf-8")
    assert F.verify(tmp_path, {"a.txt": good["a.txt"]}) == ["changed: a.txt"]


# --------------------------------------------------------------------------
# One run end to end on a tiny synthetic benchmark (scripted LLM, subprocess sandbox)
# --------------------------------------------------------------------------
QUESTIONS = [
    {"id": 1, "question": "Mean of x?", "concepts": ["Summary Statistics"], "constraints": "Round to 2 decimals.",
     "format": "@mean_x[value]", "file_name": "t.csv", "level": "easy"},
    {"id": 2, "question": "Max of y and the name of the top row?", "concepts": ["Summary Statistics"],
     "constraints": "", "format": "@max_y[value] @top[name]", "file_name": "t.csv", "level": "hard"},
    {"id": 3, "question": "Sum of x?", "concepts": ["Feature Engineering"], "constraints": "",
     "format": "@sum_x[value]", "file_name": "t.csv", "level": "medium"},
]
LABELS = [{"id": 1, "common_answers": [["mean_x", "2.00"]]},
          {"id": 2, "common_answers": [["max_y", "30"], ["top", "c"]]},
          {"id": 3, "common_answers": [["sum_x", "6"]]}]


def _bench(tmp_path, monkeypatch):
    data = tmp_path / "datasets"
    base = data / D.DATA_REL
    (base / "da-dev-tables").mkdir(parents=True)
    (base / "da-dev-tables" / "t.csv").write_text("name,x,y\na,1,10\nb,2,20\nc,3,30\n", encoding="utf-8")
    (base / "da-dev-questions.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS), encoding="utf-8")
    (base / "da-dev-labels.jsonl").write_text("\n".join(json.dumps(x) for x in LABELS), encoding="utf-8")
    sums = tmp_path / "files.sha256"
    sums.write_text("".join(f"{F.sha256(base / r)}  {r}\n" for r in F.wanted_files(base)), encoding="utf-8")
    monkeypatch.setattr(F, "CHECKSUMS", sums)
    monkeypatch.setattr(D, "SAMPLE_FILE", tmp_path / "sample_ids.json")
    D.write_sample(data)
    assert D.load_sample()["ids"] == [1, 2, 3]                   # 3 questions: the sample is all of them
    return load_config(env={}, sandbox_mode="subprocess", step_timeout_s=5, hard_timeout_grace_s=8,
                       datasets_dir=str(data), runs_dir=str(tmp_path / "runs"),
                       eval_outage_wait_s=0, eval_outage_checks=1)


class ByQuestionLLM:
    """Scripted replies per question; {DATA} becomes the data path given in the prompt."""

    def __init__(self, scripts: dict):
        self.scripts = {k: list(v) for k, v in scripts.items()}

    def chat(self, messages, num_predict=None):
        text = messages[1]["content"]
        key = next(k for k in self.scripts if f"TASK: {k}" in text)
        path = re.search(r"^DATA FILE: (.+)$", text, re.M).group(1).strip()
        return ChatResult(self.scripts[key].pop(0).replace("{DATA}", repr(path)), "scripted", 5, 5, 0.0, 1, "stop")

    def health(self, warmup=True):
        return {"ok": True}


def py(code):
    return f"Computing.\n```python\n{code}\n```"


def test_run_scores_with_the_official_rule_and_resumes(tmp_path, monkeypatch):
    cfg = _bench(tmp_path, monkeypatch)
    llm = ByQuestionLLM({
        "Mean of x?": [py("df = load_data({DATA})\nanswer = {'mean_x': round(df['x'].mean(), 2)}\nprint(answer)"),
                       "FINAL: done"],
        "Max of y": [py("df = load_data({DATA})\nprint(df['y'].max())"), "FINAL: @max_y[30] @top[a]"],
        "Sum of x?": [py("x = nope")] * 4,                         # never ends with FINAL
    })
    logs = []
    out = RD.run(cfg, "dab-test", llm=llm, sleep=lambda s: None, log=logs.append)
    assert out["exit_code"] == 0 and out["ran"] == 3, logs
    run_dir = tmp_path / "runs" / "dab-test"
    r1 = json.loads((run_dir / "results" / "DAB_001.json").read_text(encoding="utf-8"))
    assert r1["correct"] and r1["predicted"] == {"mean_x": "2.0"} and r1["answer_source"] == "answer_dict"
    r2 = json.loads((run_dir / "results" / "DAB_002.json").read_text(encoding="utf-8"))
    assert not r2["correct"] and r2["n_sub_correct"] == 1 and r2["error"] == "wrong_value"
    assert r2["answer_source"] == "final_text"
    r3 = json.loads((run_dir / "results" / "DAB_003.json").read_text(encoding="utf-8"))
    assert not r3["correct"] and r3["error"].startswith("no_final:")

    s = RD.write_summary(run_dir)
    assert s["complete"] and s["question_accuracy"]["k"] == 1 and s["question_accuracy"]["n"] == 3
    assert s["subquestion_accuracy"] == RD._rate(2, 4) and s["errors"] == {"no_final": 1, "wrong_value": 1}
    md = (run_dir / "dabench_summary.md").read_text(encoding="utf-8")
    assert "33.3% (1/3; KTC 95% Wilson" in md and "Trạng thái: đủ" in md

    # resume: nothing left to run; another configuration is refused (no overwrite)
    again = RD.run(cfg, "dab-test", llm=ByQuestionLLM({}), sleep=lambda s: None, log=logs.append)
    assert again["exit_code"] == 0 and again["ran"] == 0
    other = cfg.replace(temperature=0.7)
    assert RD.run(other, "dab-test", llm=llm, log=logs.append)["exit_code"] == 6


def test_run_refuses_a_changed_benchmark_file(tmp_path, monkeypatch):
    cfg = _bench(tmp_path, monkeypatch)
    (Path(cfg.datasets_dir) / D.DATA_REL / "da-dev-tables" / "t.csv").write_text("name,x\nz,9\n", encoding="utf-8")
    logs = []
    out = RD.run(cfg, "dab-x", llm=ByQuestionLLM({}), log=logs.append)
    assert out == {"exit_code": 2, "stopped": "benchmark_files"} and "changed" in logs[0]
