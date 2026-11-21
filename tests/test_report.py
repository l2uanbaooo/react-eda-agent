"""report.py: fixed template, interactive offline HTML, judge text without
appendix / system names / ground truth, deterministic parts computed from the file."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import report as R  # noqa: E402
from data import load_data  # noqa: E402

DATASETS = ROOT / "datasets"
FIG = {"data": [{"type": "scatter", "mode": "lines", "x": ["2023-01", "2023-02"], "y": [1.0, 2.0], "name": "revenue"}],
       "layout": {"title": {"text": "Monthly revenue"}, "xaxis": {"title": {"text": "month"}},
                  "yaxis": {"title": {"text": "revenue"}}}}


def _fake_run(tmp_path: Path, dataset: str, failed: set = frozenset()) -> Path:
    run = tmp_path / "runs" / "fake-run"
    (run / "results").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({
        "model": "qwen2.5-coder:14b", "sandbox": "docker", "git": {"commit": "abc1234def"},
        "experiment": {"temperature": 0.1, "seed": 42, "profiling": True, "reflexion": True}}), encoding="utf-8")
    for t in R.tasks_by_dataset()[dataset]:
        ok = t["id"] not in failed
        res = {"task_id": t["id"], "status": "final" if ok else "max_steps", "answer_found": ok,
               "answer": {"value": 123.45} if ok else None, "final_text": f"Agent says {t['id']}." if ok else None,
               "passed": ok, "check": {"status": "PASS", "reason": "SECRET_CHECK_REASON"},
               "steps": 3, "n_exec": 2, "n_exec_errors": 0, "n_repeated_code": 0, "duration_s": 12.5}
        if t["group"] == "G5":
            res["answer"] = t["params"]["figure"]
            out = run / "outputs" / t["id"]
            out.mkdir(parents=True)
            (out / f"{t['params']['figure']}.json").write_text(json.dumps(FIG), encoding="utf-8")
        (run / "results" / f"{t['id']}.json").write_text(json.dumps(res), encoding="utf-8")
    return run


def test_sales_report_html_and_judge_text(tmp_path):
    run = _fake_run(tmp_path, "synthetic/sales.csv", failed={"G3_04"})
    out = R.build_report("synthetic/sales.csv", run, tmp_path / "reports", DATASETS)
    page = (out / "report.html").read_text(encoding="utf-8")
    judge = (out / "report_judge.md").read_text(encoding="utf-8")
    meta = json.loads((out / "report.json").read_text(encoding="utf-8"))
    # fixed template, in order
    pos = [page.index(f"<h2>{s}</h2>") for s in R.SECTIONS]
    assert pos == sorted(pos)
    # interactive and offline: plotly.js embedded once, no CDN, one div per chart
    no_external_script = re.search(r"<script[^>]*\ssrc=", page) is None
    assert page.count("<script type='text/javascript'>") == 1 and no_external_script
    assert meta["n_charts"]["agent"] == 1 and meta["n_charts"]["auto"] >= 1
    body = page.split("</head>", 1)[1]               # <head> holds the plotly.js library itself
    assert body.count("Plotly.newPlot") == sum(meta["n_charts"].values())
    # agent findings with provenance; the failed task is reported as such
    # (booleans, so a failure does not make pytest diff a 4 MB page)
    assert all(s in page for s in ("Agent says G2_01.", "(agent)", "(tự động)",
                                   "Không có kết quả</b> (trạng thái: max_steps)"))
    assert meta["missing_answers"] == ["G3_04"]
    assert "1 câu hỏi không có kết quả: G3_04." in judge
    # no ground truth or checker verdict anywhere (body only: the embedded plotly.js in <head> is library code)
    for text in (body, judge):
        leaked = [w for w in ("SECRET_CHECK_REASON", "PASS", "FAIL") if w in text]
        assert leaked == []
    # judge text: sections 1-7, no appendix, no system/model/run names, no source labels, chart as a card
    assert all(f"## {s}" in judge for s in R.SECTIONS[:7]) and R.SECTIONS[7] not in judge
    for leak in ("qwen", "docker", "fake-run", "abc1234", "(agent)", "(tự động)", "Plotly"):
        assert leak not in judge, leak
    assert "CHART: loại=scatter; tiêu đề=Monthly revenue; trục x=month; trục y=revenue" in judge
    # deterministic numbers come from the file itself
    df = load_data(DATASETS / "synthetic/sales.csv")
    assert f"{int(df.duplicated().sum())} dòng trùng lặp hoàn toàn" in judge
    assert R.CAUSAL_NOTE in judge


def test_excel_report_covers_every_sheet(tmp_path):
    run = _fake_run(tmp_path, "synthetic/hr.xlsx")
    out = R.build_report("synthetic/hr.xlsx", run, tmp_path / "reports", DATASETS)
    judge = (out / "report_judge.md").read_text(encoding="utf-8")
    for s in pd.ExcelFile(DATASETS / "synthetic/hr.xlsx").sheet_names:
        assert f"Kích thước ({s})" in judge
    assert "sheet nhỏ, hiển thị đầy đủ" in judge          # small lookup sheet shown in full


def test_column_checks_and_outliers():
    df = pd.DataFrame({"sex": ["M", "m", "Male", "F", "f", None],
                       "cost": ["1.000", "2000", "3.500", "40", "x", "7"],
                       "v": [1, 2, 3, 4, 5, 100]})
    info = {i["column"]: i for i in R.column_info(df)}
    assert any(n.startswith("cách viết không thống nhất") for n in info["sex"]["notes"])
    assert info["sex"]["missing"] == 1 and "số lưu dạng text" in info["cost"]["notes"]
    out = R.iqr_outliers(df)
    assert [(c, n) for c, n, *_ in out] == [("v", 1)]
    card = R.chart_card(FIG, "Monthly revenue")
    assert card.startswith("CHART: loại=scatter") and "revenue [scatter, 2 điểm]" in card


def test_num_has_no_scientific_notation_for_big_numbers():
    assert R._num(20640.0) == "20640" and R._num(452600.0) == "452600" and R._num(3.1415926) == "3.142"
    assert R.md_to_html("# Phân tích chưa hoàn tất").startswith("<h2>")
