"""Robustness battery: files the project has never seen. The deterministic part of the pipeline
(loader, profile for the prompt, preview for the UI, report tables) must not crash, must read the
data correctly, and must give a clear message when a file cannot be read. (The LLM part cannot
be guaranteed; see eval/ROBUSTNESS.md.)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import report as R  # noqa: E402
from data import DataLoadError, load_data, preview, profile_file  # noqa: E402

RNG = np.random.default_rng(7)
N = 120


def base_df(n=N):
    return pd.DataFrame({"id": range(1, n + 1), "city": RNG.choice(["Hà Nội", "Huế", "Đà Nẵng"], n),
                         "price": np.round(RNG.normal(1234.5, 300, n), 2),
                         "day": pd.date_range("2024-01-01", periods=n).strftime("%d/%m/%Y"),
                         "flag": RNG.choice([True, False], n)})


def w_csv(p, df, **kw):
    df.to_csv(p, index=False, **kw)


CASES = {}


def case(name):
    def deco(fn):
        CASES[name] = fn
        return fn
    return deco


@case("csv_semicolon_decimal_comma.csv")
def _(p):
    w_csv(p, base_df(), sep=";", decimal=",")


@case("csv_utf8_bom_crlf.csv")
def _(p):
    p.write_bytes(base_df().to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig"))


@case("csv_cp1252.csv")
def _(p):
    p.write_bytes(base_df().assign(city="café").to_csv(index=False).encode("cp1252"))


@case("csv_utf16.csv")
def _(p):
    p.write_bytes(base_df().to_csv(index=False).encode("utf-16"))


@case("csv_quoted_newlines.csv")
def _(p):
    df = base_df()
    df.loc[0, "city"] = "line1\nline2, with comma"
    w_csv(p, df)


@case("csv_metadata_rows_before_header.csv")
def _(p):
    p.write_text("Report generated 2024-05-01\nSource: ministry\n\n" + base_df().to_csv(index=False), encoding="utf-8")


@case("txt_pipe.txt")
def _(p):
    w_csv(p, base_df(), sep="|")


@case("data.tsv")
def _(p):
    w_csv(p, base_df(), sep="\t")


@case("csv_thousands_quoted.csv")
def _(p):
    w_csv(p, base_df().assign(price=lambda d: d.price.map(lambda v: f"{v * 1000:,.2f}")))


@case("xlsx_multi_sheet.xlsx")
def _(p):
    with pd.ExcelWriter(p) as w:
        base_df().to_excel(w, sheet_name="Sheet 1", index=False)
        base_df(10).to_excel(w, sheet_name="Notes", index=False)
        pd.DataFrame().to_excel(w, sheet_name="Empty", index=False)


@case("xlsx_title_rows.xlsx")
def _(p):
    with pd.ExcelWriter(p) as w:
        base_df().to_excel(w, sheet_name="Data", index=False, startrow=3)


@case("json_records.json")
def _(p):
    p.write_text(base_df().to_json(orient="records", force_ascii=False), encoding="utf-8")


@case("json_nested.json")
def _(p):
    rows = [{"id": i, "user": {"name": f"u{i}", "age": 20 + i % 30}, "tags": ["a", "b"]} for i in range(N)]
    p.write_text(json.dumps(rows), encoding="utf-8")


@case("json_wrapped.json")
def _(p):
    p.write_text(json.dumps({"meta": {"v": 1}, "data": base_df().to_dict(orient="records")}), encoding="utf-8")


@case("data.jsonl")
def _(p):
    p.write_text(base_df().to_json(orient="records", lines=True, force_ascii=False), encoding="utf-8")


@case("data.parquet")
def _(p):
    base_df().assign(ts=pd.date_range("2024-01-01", periods=N, tz="UTC"),
                     c=lambda d: d.city.astype("category")).to_parquet(p)


@case("csv_ragged_rows.csv")
def _(p):
    lines = base_df().to_csv(index=False).splitlines()
    lines[5] += ",extra,fields"
    lines[9] = lines[9].rsplit(",", 2)[0]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


@case("single_column.csv")
def _(p):
    pd.DataFrame({"x": range(50)}).to_csv(p, index=False)


@case("one_row.csv")
def _(p):
    base_df(1).to_csv(p, index=False)


@case("header_only.csv")
def _(p):
    p.write_text("a,b,c\n", encoding="utf-8")


@case("all_nan_and_constant_columns.csv")
def _(p):
    w_csv(p, base_df().assign(empty=np.nan, const=7))


@case("duplicate_and_numeric_column_names.csv")
def _(p):
    p.write_text("a,a,2024,b\n1,2,3,x\n4,5,6,y\n7,8,9,z\n", encoding="utf-8")


@case("wide_300_columns.csv")
def _(p):
    pd.DataFrame(RNG.normal(size=(60, 300)), columns=[f"c{i}" for i in range(300)]).to_csv(p, index=False)


@case("long_text_column.csv")
def _(p):
    w_csv(p, base_df().assign(note="lorem ipsum " * 400))


@case("big_300k_rows.csv")
def _(p):
    pd.DataFrame({"a": RNG.normal(size=300_000), "b": RNG.integers(0, 5, 300_000)}).to_csv(p, index=False)


READ_AS_BASE = {"csv_semicolon_decimal_comma.csv", "csv_utf8_bom_crlf.csv", "csv_quoted_newlines.csv", "txt_pipe.txt",
                "data.tsv", "json_records.json", "json_wrapped.json", "data.jsonl", "data.parquet",
                "csv_thousands_quoted.csv", "csv_utf16.csv", "csv_cp1252.csv", "csv_metadata_rows_before_header.csv",
                "xlsx_title_rows.xlsx", "xlsx_multi_sheet.xlsx"}


@pytest.mark.parametrize("name", sorted(CASES))
def test_pipeline_survives_and_reads_correctly(tmp_path, name):
    path = tmp_path / name
    CASES[name](path)
    df = load_data(path)
    assert isinstance(df, pd.DataFrame) and df.shape[1] >= 1
    assert "SHAPE:" in profile_file(path)
    pv = preview(path)                                    # what the UI shows before the analysis
    assert pv["sheets"] and all(s["columns"] is not None for s in pv["sheets"])
    frames, sheets = R.load_frames(path)
    sec = [[] for _ in R.SECTIONS]
    R._deterministic_sections(sec, frames, sheets)        # report tables must not crash
    if name in READ_AS_BASE:
        assert list(df.columns)[:3] == ["id", "city", "price"] and len(df) == N, (name, list(df.columns), len(df))
    if name == "csv_semicolon_decimal_comma.csv":
        assert pd.api.types.is_float_dtype(df["price"])
    if name == "csv_ragged_rows.csv":
        assert df.attrs["source"].get("bad_lines_skipped") and len(df) >= N - 3
    if name == "xlsx_multi_sheet.xlsx":
        assert len(sheets) == 3
    if name == "json_nested.json":
        assert len(df) == N


def test_unreadable_files_give_clear_errors(tmp_path):
    for name, content, needle in [("empty.csv", b"", "empty"), ("x.xls", b"abc", ".xlsx"), ("x.docx", b"abc", "unsupported"),
                                  ("broken.json", b"{not json", "json"), ("broken.parquet", b"not parquet", "parquet")]:
        p = tmp_path / name
        p.write_bytes(content)
        with pytest.raises(DataLoadError) as e:
            load_data(p)
        assert needle in str(e.value).lower(), (name, str(e.value))
    with pytest.raises(DataLoadError):
        preview(tmp_path / "missing.csv")
