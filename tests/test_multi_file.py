"""multi_file and plan_review (app only, both flags off by default): other files of the folder are offered to
the agent (path inside the sandbox + short profile) and it may load and join them; propose_plan is one LLM call
that returns a plan the user edits. Subprocess sandbox, scripted LLM, no network."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app as APP  # noqa: E402
import chat as C  # noqa: E402
import open_mode as OM  # noqa: E402
import prompts as P  # noqa: E402
from config import load_config  # noqa: E402
from llm import ChatResult  # noqa: E402
from sandbox import sandbox_data_path  # noqa: E402


class Scripted:
    """Replies in order; {DATA} = DATA FILE path, {OTHER} = first path listed under OTHER DATA FILES."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, num_predict=None, overrides=None):
        self.calls.append(messages)
        text = messages[-1]["content"]
        r = self.replies.pop(0)
        m = re.search(r"^DATA FILE: (.+)$", text, re.M)
        o = re.search(r"^OTHER DATA FILES.*\n- (.+)$", text, re.M)
        if m:
            r = r.replace("{DATA}", repr(m.group(1).strip()))
        if o:
            r = r.replace("{OTHER}", repr(o.group(1).strip()))
        return ChatResult(r, "scripted", 10, 10, 0.01, 1, "stop")


def code(src):
    return f"Doing it.\n```python\n{src}\n```"


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "data"
    (d / "sub").mkdir(parents=True)
    (d / "orders.csv").write_text("order_id,store,amount\n1,A,10\n2,B,20\n3,A,30\n4,C,5\n", encoding="utf-8")
    (d / "stores.csv").write_text("store,region\nA,North\nB,South\n", encoding="utf-8")
    (d / "sub" / "extra.csv").write_text("x\n1\n", encoding="utf-8")
    return d


def cfg_(tmp_path, **kw):
    kw = {"sandbox_mode": "subprocess", **kw}
    return load_config(env={}, step_timeout_s=10, hard_timeout_grace_s=6,
                       runs_dir=str(tmp_path / "runs"), datasets_dir=str(tmp_path / "data"), **kw)


def test_flags_are_off_by_default_and_change_the_experiment_hash():
    base = load_config(env={})
    assert base.multi_file is False and base.plan_review is False
    assert base.replace(multi_file=True).experiment_hash() != base.experiment_hash()


def test_other_files_only_with_the_flag(tmp_path, folder):
    assert OM.other_files(cfg_(tmp_path), folder, ["stores.csv"]) == []
    cfg = cfg_(tmp_path, multi_file=True, multi_file_max=2)
    out = OM.other_files(cfg, folder, ["stores.csv", "stores.csv", "sub/extra.csv", "orders.csv"])
    assert [p for p, _ in out] == [str((folder / "stores.csv").resolve()), str((folder / "sub/extra.csv").resolve())]
    assert "region" in out[0][1] and len(out[0][1]) <= cfg.multi_file_profile_chars + 50
    bad = OM.other_files(cfg, folder, ["missing.csv"])
    assert bad[0][1].startswith("(profile failed")


def test_sandbox_data_path_docker_and_subprocess(tmp_path, folder):
    assert sandbox_data_path(cfg_(tmp_path, sandbox_mode="docker"), folder, "sub\\extra.csv") == "/data/sub/extra.csv"
    assert sandbox_data_path(cfg_(tmp_path), folder, "sub/extra.csv") == str((folder / "sub/extra.csv").resolve())


def test_multi_file_text_full_and_short():
    files = [("/data/a.csv", "rows: 2\ncols: x"), ("/data/b.csv", "rows: 3")]
    full, short = P.multi_file_text(files), P.multi_file_text(files, short=True)
    assert full.startswith(P.MULTI_FILE_HEAD) and "- /data/a.csv\nrows: 2" in full
    assert "- /data/b.csv" in short and "rows:" not in short
    assert P.multi_file_text([]) == ""


def test_run_open_joins_two_files(tmp_path, folder):
    cfg = cfg_(tmp_path, multi_file=True)
    join = ("df = load_data({DATA})\nst = load_data({OTHER})\nm = df.merge(st, on='store', how='left')\n"
            "print(len(df), len(m), int(m['region'].isna().sum()))\nanswer = {'key_findings': ['4 rows'], "
            "'cleaning': [], 'figures': []}\nprint(answer)")
    llm = Scripted([code(join), "FINAL: joined", "## 1. Tổng quan\n4 dòng."])
    run_dir = tmp_path / "runs" / "multi"
    OM.prepare_manifest(run_dir, cfg)
    res = OM.run_open(cfg, llm, "orders.csv", run_dir, other_rels=["stores.csv"])
    first = llm.calls[0][1]["content"]
    assert P.MULTI_FILE_HEAD in first and "region" in first
    assert res["other_files"] == [str((folder / "stores.csv").resolve())]
    assert res["phase1"]["status"] == "final" and res["phase1"]["n_exec_errors"] == 0
    log = (run_dir / res["log"]).read_text(encoding="utf-8")
    assert "4 4 1" in log                                                # rows before/after join, 1 unmatched


def test_run_open_without_the_flag_is_unchanged(tmp_path, folder):
    cfg = cfg_(tmp_path)
    llm = Scripted([code("df = load_data({DATA})\nprint(len(df))"), "FINAL: ok", "## 1. Tổng quan\n4 dòng."])
    run_dir = tmp_path / "runs" / "single"
    OM.prepare_manifest(run_dir, cfg)
    res = OM.run_open(cfg, llm, "orders.csv", run_dir, other_rels=["stores.csv"])
    assert "OTHER DATA FILES" not in llm.calls[0][1]["content"] and "other_files" not in res


def test_propose_plan_needs_the_flag_and_makes_one_call(tmp_path, folder):
    with pytest.raises(ValueError):
        OM.propose_plan(cfg_(tmp_path), Scripted([]), folder, "orders.csv")
    llm = Scripted(["1. Đếm dòng theo store.\n2. Nối với stores.csv theo store.\n3. Vẽ amount theo region."])
    cfg = cfg_(tmp_path, plan_review=True, multi_file=True)
    plan = OM.propose_plan(cfg, llm, folder, "orders.csv", "doanh thu theo vùng", ["stores.csv"])
    assert plan.startswith("1.") and len(llm.calls) == 1
    msg = llm.calls[0][1]["content"]
    assert "USER REQUEST: doanh thu theo vùng" in msg and "DATA FILE: orders.csv" in msg and "region" in msg
    assert llm.calls[0][0]["content"] == P.PLAN_SYSTEM


def test_ask_question_with_other_files(tmp_path, folder):
    cfg = cfg_(tmp_path, multi_file=True)
    llm = Scripted([code("df = load_data({DATA})\nst = load_data({OTHER})\n"
                         "answer = df.merge(st, on='store')['amount'].sum()\nprint(answer)"), "FINAL: 60"])
    out = APP.ask_question(folder, "orders.csv", cfg, llm, "Tổng amount của các store có vùng?",
                           other_rels=["stores.csv"])
    assert out["status"] == "final" and out["answer"] == 60
    assert P.MULTI_FILE_HEAD in llm.calls[0][1]["content"]


def test_chat_lists_other_files_in_full_once_then_paths_only(tmp_path, folder):
    cfg = cfg_(tmp_path, multi_file=True, chat_mode=True)
    llm = Scripted([code("df = load_data({DATA})\nst = load_data({OTHER})\nm = df.merge(st, on='store')\n"
                         "answer = len(m)\nprint(answer)"), "FINAL: 3",
                    code("answer = m.groupby('region')['amount'].sum().to_dict()\nprint(answer)"), "FINAL: ok"])
    s = C.ChatSession(cfg, llm, folder, "orders.csv", other_rels=["stores.csv"]).start()
    try:
        assert s.ask("nối hai file").answer == 3
        t2 = s.ask("tổng amount theo vùng")
        assert t2.answer == {"North": 40, "South": 20}
        first, second = llm.calls[0][1]["content"], llm.calls[2][1]["content"]
        assert "region" in first and P.MULTI_FILE_HEAD in second and "stores.csv" in second
        assert "store,region" not in second and "region" not in second.split(P.MULTI_FILE_HEAD)[1]
    finally:
        s.close()


def test_page_multi_file_and_plan_widgets(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert APP.MULTI_OVERRIDES == {"multi_file": True} and APP.PLAN_OVERRIDES == {"plan_review": True}
    for k in ("multi_file", "plan_review"):
        assert k not in APP.DEMO_OVERRIDES
    plan = at.checkbox(key="plan_mode")
    plan.check().run()
    assert not at.exception
    assert at.text_area(key="plan_text").value == ""
    assert any(b.label == "Phân tích" and b.disabled for b in at.button)        # no plan yet -> cannot run
    at.text_area(key="plan_text").set_value("1. Đếm dòng.").run()
    assert [b.disabled for b in at.button if b.label == "Phân tích"] == [False]


def test_page_offers_joint_analysis_only_for_several_files():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not [c for c in at.checkbox if c.key == "multi_file"]                 # one file: no checkbox
    pick = at.multiselect(key="picked_files")
    pick.set_value(pick.options[:2]).run()
    assert not at.exception
    at.checkbox(key="multi_file").check().run()
    assert not at.exception
    second = pick.options[1]
    at.selectbox(key="main_file").set_value(second).run()
    assert any(c.value.startswith(f"File chính: {second}.") for c in at.caption)
    assert not [i for i in at.info if "dùng một file" in i.value]
    at.radio(key="mode").set_value(APP.MODE_ASK).run()
    assert not at.exception and not [i for i in at.info if "dùng một file" in i.value]
