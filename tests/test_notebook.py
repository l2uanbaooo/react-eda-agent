import json

import notebook


def _log(tmp_path):
    events = [
        {"event": "start", "data_path": "/data/sub/a.csv"},
        {"event": "step", "step": 1, "thought": "load", "code": "df = load_data('/data/sub/a.csv')\nprint(len(df))",
         "exec": {"ok": True}, "stdout": "2\n"},
        {"event": "step", "step": 2, "code": "df['nope']", "exec": {"ok": False, "error": "KeyError: 'nope'"}},
        {"event": "step", "step": 3, "code": "print(len(df))", "repeated_code": True},   # never executed
        {"event": "phase2", "status": "ok"},
    ]
    path = tmp_path / "a.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    return path


def test_code_steps_keeps_executed_steps_only(tmp_path):
    steps = notebook.code_steps(notebook.read_log(_log(tmp_path)))
    assert [(s["step"], s["ok"]) for s in steps] == [(1, True), (2, False)]


def test_notebook_runs_top_to_bottom(tmp_path, capsys):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.csv").write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    nb = json.loads(notebook.notebook_json(_log(tmp_path), tmp_path, "sub/a.csv"))
    ns = {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":                    # the failed step must not be a code cell
            exec("".join(cell["source"]), ns)
    assert capsys.readouterr().out == "2\n"


def test_sandbox_paths_become_notebook_folders():
    dirs = notebook._sandbox_dirs([{"event": "start", "data_path": "/data/sub/a.csv"}], "sub/a.csv")
    assert dirs == {"/tmp": "TMP_DIR", "/output": "OUTPUT_DIR", "/data": "DATA_DIR"}
    cases = {
        "load_data('/data/sub/a.csv')": "load_data(DATA_DIR + '/sub/a.csv')",
        'load_data("/data/other.xlsx")': 'load_data(DATA_DIR + "/other.xlsx")',
        "df.to_pickle('/tmp/df.pkl')": "df.to_pickle(TMP_DIR + '/df.pkl')",
        "p = f'/tmp/{name}.pkl'": "p = f'{TMP_DIR}/{name}.pkl'",
        "p = '/tmp/%s.pkl' % n": "p = TMP_DIR + '/%s.pkl' % n",
        "p = '/tmp/{}.csv'.format(n)": "p = TMP_DIR + '/{}.csv'.format(n)",
        "os.path.join('/output', 'x.json')": "os.path.join(OUTPUT_DIR + '', 'x.json')",
        "p = r'/tmp/x'": "p = r'/tmp/x'",                                   # raw string: left as is
        "p = '/tmpfoo/x'": "p = '/tmpfoo/x'",                               # another folder
        "s = 'see /tmp/x'": "s = 'see /tmp/x'",                             # not at the start of the string
    }
    for src, want in cases.items():
        assert notebook._localize_paths(src, dirs) == want, src
    assert "DATA_DIR" not in notebook._sandbox_dirs([{"event": "start", "data_path": "a.csv"}], "a.csv").values()


def test_notebook_with_tmp_files_runs_and_prints_like_the_sandbox(tmp_path, capsys, monkeypatch):
    import plotly.basedatatypes
    monkeypatch.setattr(plotly.basedatatypes.BaseFigure, "show", lambda self, *a, **k: None)
    (tmp_path / "a.csv").write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    events = [
        {"event": "start", "data_path": "/data/a.csv"},
        {"event": "step", "step": 1, "code": "df = load_data('/data/a.csv')\ndf.to_pickle('/tmp/t_nb.pkl')",
         "exec": {"ok": True}, "stdout": ""},
        {"event": "step", "step": 2, "code": "d2 = pd.read_pickle(f'/tmp/t_nb.pkl')\nprint(d2['y'].sum())\n"
                                             "save_fig(px.bar(d2, x='x', y='y'), 'bars')",
         "exec": {"ok": True}, "stdout": "6\n[save_fig] saved figure 'bars'\n"},
    ]
    log = tmp_path / "b.jsonl"
    log.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    nb = json.loads(notebook.notebook_json(log, tmp_path, "a.csv"))
    ns = {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert "'/tmp/" not in "".join(cell["source"]) and "'/data/" not in "".join(cell["source"])
            exec("".join(cell["source"]), ns)
    assert capsys.readouterr().out == events[2]["stdout"]                # same lines as the logged stdout
