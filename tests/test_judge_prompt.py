"""The pre-registered judge prompt (eval/judge_prompt.txt) keeps its shape:
6 criteria, each with described levels 1/3/5, one {report} slot, JSON output."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = (ROOT / "eval" / "judge_prompt.txt").read_text(encoding="utf-8")


def test_six_criteria_with_levels_1_3_5():
    for c in ("c1", "c2", "c3", "c4", "c5", "c6"):
        block = PROMPT.split(f"\n{c}. ")[1].split("\nc")[0].split("\nOUTPUT")[0]
        assert re.findall(r"^\s+([1-5]) = ", block, re.M) == ["1", "3", "5"], c


def test_single_report_slot_filled_by_replace():
    assert PROMPT.count("{report}") == 1 and PROMPT.rstrip().endswith("{report}")
    filled = PROMPT.replace("{report}", "# Báo cáo\n{not a slot}")
    assert '{"c1": <1-5>' in filled and "{not a slot}" in filled      # str.format would break on the JSON braces


def test_output_contract():
    assert '"comment"' in PROMPT and "exactly one JSON object" in PROMPT
