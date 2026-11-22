"""Open-mode prompts (fixed before the first open-mode run): the EDA task holds
nothing from the eval tasks, the writer prompt asks for the 7 template sections
and is filled in one pass."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prompts as P  # noqa: E402

SECTIONS_1_7 = ["1. Tổng quan dataset", "2. Cấu trúc và kiểu dữ liệu", "3. Chất lượng dữ liệu",
                "4. Thống kê mô tả và so sánh nhóm", "5. Quan hệ giữa các biến", "6. Biểu đồ",
                "7. Kết luận và khuyến nghị"]


def test_eda_task_contains_nothing_from_the_eval_tasks():
    tasks = json.loads((ROOT / "eval" / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    text = (P.OPEN_EDA_QUESTION + P.OPEN_ANSWER_FORMAT + P.OPEN_EXTRA).lower()
    for t in tasks:
        assert t["question"].lower()[:60] not in text
    for leak in ("revenue", "salary", "sensor", "diagnosis", "payment", "data_dictionary"):
        assert leak not in text
    assert "save_fig" in P.OPEN_EDA_QUESTION and "key_findings" in P.OPEN_ANSWER_FORMAT


def test_writer_prompt_sections_and_rules():
    pos = [P.REPORT_WRITER_TEMPLATE.index(f"## {s}") for s in SECTIONS_1_7]
    assert pos == sorted(pos)
    assert "Vietnamese" in P.REPORT_WRITER_TEMPLATE and "correlation does not imply causation" in P.REPORT_WRITER_TEMPLATE
    for slot in P.REPORT_SLOTS:                      # `actions` exists only in the v2 template; the original is unchanged
        assert P.REPORT_WRITER_TEMPLATE.count("{" + slot + "}") == (0 if slot in ("actions", "request") else 1)
        assert P.REPORT_WRITER_TEMPLATE_V2.count("{" + slot + "}") == (0 if slot == "answer" else 1)


def test_writer_prompt_filled_in_one_pass():
    msgs = P.report_writer_messages("a.csv", "PROFILE {x}", "print({'k': 1}) -> {steps}", '{"key_findings": []}',
                                    "CHART: loại=bar")
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    assert "PROFILE {x}" in user and "-> {steps}" in user              # braces in values kept verbatim
    assert all("{" + s + "}" not in user.replace("-> {steps}", "") for s in P.REPORT_SLOTS)


def test_guard_writer_template_has_no_typed_answer():
    t = P.REPORT_WRITER_TEMPLATE_GUARD
    assert "{answer}" not in t and "YOUR SUMMARY" not in t and "CHARTS SAVED (read from the output folder" in t
    assert all(f"## {s}" in t for s in SECTIONS_1_7)
    msgs = P.report_writer_messages("a.csv", "prof", "steps", "TYPED 4242", "cards", guard=True)
    assert "TYPED 4242" not in msgs[1]["content"]
    r = P.open_guard_refusal(2, 4, 0, 2)
    assert "2 code steps" in r and "at least 4" in r and "0 charts" in r


def test_error_hint_v2_only_with_flag():
    err = "ValueError: could not convert string to float: 'NEAR BAY'"
    assert "pd.to_numeric(..., errors='coerce') or pd.to_datetime" in P.error_hint(err, 20)          # old hint kept
    v2 = P.error_hint(err, 20, v2=True)
    assert "numeric_only=True" in v2 and "Do NOT convert" in v2
    assert P.error_hint("KeyError: 'x'", 20, v2=True) == P.error_hint("KeyError: 'x'", 20)
    from config import load_config
    assert load_config(env={}).error_hint_v2 is False
