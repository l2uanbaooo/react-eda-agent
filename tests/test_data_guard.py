"""data_guard (eval/open_hint_registration.md): after each step the worker flags columns that a type
conversion destroyed (lesson S3). Runs in the real worker (subprocess, and Docker when available), because
importing sandbox/worker.py would redirect this process's stdout.

The sales case replays the code the agent really ran in open-lite-s42 (runs/open-lite-s42/logs/
synthetic_sales_csv.jsonl): steps 1-3 are valid cleaning (no warning), step 5 turns region/product/category
into numbers and fills 0, which destroyed the three columns (warning required)."""
from pathlib import Path

import pytest

from config import load_config
from sandbox import DockerSandbox, ExecResult, SubprocessSandbox, format_observation
from sandbox.docker_sandbox import docker_available, image_exists

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
CFG = load_config(env={}, step_timeout_s=20, hard_timeout_grace_s=8, data_guard=True)
_ok, _msg = docker_available()
needs_docker = pytest.mark.skipif(not (_ok and image_exists(CFG.docker_image)), reason=f"Docker not ready ({_msg})")

SALES_STEPS = {
    1: "data = load_data({path})\nprint(data.shape)\nprint(data.dtypes)",
    2: """missing_values = data.isnull().sum()
duplicates = data.duplicated().sum()
data['order_date'] = pd.to_datetime(data['order_date'], errors='coerce')
data_cleaned = data.copy()
data_cleaned['discount'].fillna(0, inplace=True)
data_cleaned['region'].fillna('Unknown', inplace=True)""",
    3: "print(data_cleaned.groupby('region').agg({'quantity': 'mean', 'revenue': 'mean'}))",
    5: """data_cleaned['region'] = pd.to_numeric(data_cleaned['region'], errors='coerce')
data_cleaned['product'] = pd.to_numeric(data_cleaned['product'], errors='coerce')
data_cleaned['category'] = pd.to_numeric(data_cleaned['category'], errors='coerce')
data_cleaned['region'].fillna(0, inplace=True)
data_cleaned['product'].fillna(0, inplace=True)
data_cleaned['category'].fillna(0, inplace=True)
correlations = data_cleaned.corr()""",
}


@pytest.fixture(params=["subprocess", pytest.param("docker", marks=[pytest.mark.docker, needs_docker])])
def make_box(request, tmp_path):
    boxes = []

    def make(cfg=CFG):
        cls = SubprocessSandbox if request.param == "subprocess" else DockerSandbox
        box = cls(cfg, DATASETS, tmp_path / f"out{len(boxes)}").start()
        boxes.append(box)
        return box
    yield make
    for b in boxes:
        b.close()


def test_real_sales_case_valid_cleaning_is_silent_and_destruction_is_flagged(make_box):
    sb = make_box()
    path = repr(sb.data_path("synthetic/sales.csv"))
    for step in (1, 2, 3):
        r = sb.run(SALES_STEPS[step].replace("{path}", path))
        assert r.ok, r.error
        assert r.data_warnings == [], (step, r.data_warnings)       # dates parsed, missing values filled: valid
    r = sb.run(SALES_STEPS[5])
    assert r.ok, r.error
    flagged = " ".join(r.data_warnings)
    for col in ("region", "product", "category"):
        assert f"data_cleaned['{col}']" in flagged
    assert "ONE value in every row" in flagged and "object -> float64" in flagged
    obs = format_observation(r, 2000)
    assert obs.count("[data warning]") == 3 and "keep text categories as text" in obs


@pytest.mark.parametrize("code", [
    "df = df.drop_duplicates()",
    "df = df[df['n'] > 2]",
    "df['num'] = pd.to_numeric(df['num'])",                        # numbers stored as text: valid conversion
    "df['num'] = pd.to_numeric(df['num'].str.replace(',', ''), errors='coerce')",
    "df['day'] = pd.to_datetime(df['day'])",
    "df['cat'] = df['cat'].astype('category')",
    "df['cat'] = df['cat'].fillna('Unknown')",
    "df['bad'] = pd.to_numeric(df['bad'], errors='coerce')",      # 1 invalid value of 6 -> NaN: normal cleaning
    "df['n'] = df['n'] * 2.0",                                     # int -> float, values kept
])
def test_valid_cleaning_gives_no_warning(make_box, code):
    sb = make_box()
    r = sb.run("df = pd.DataFrame({'n': [1, 2, 3, 4, 5, 6], 'num': ['1', '2', '3', '4', '5', '6'],"
               " 'day': ['2024-01-0%d' % i for i in range(1, 7)], 'cat': ['a', 'b', None, 'a', 'b', 'c'],"
               " 'bad': ['1', '2', '3', '4', '5', 'x']})")
    assert r.ok, r.error
    r = sb.run(code)
    assert r.ok, r.error
    assert r.data_warnings == [], r.data_warnings


def test_conversion_that_empties_a_column_is_flagged(make_box):
    sb = make_box()
    sb.run("df = pd.DataFrame({'city': ['Hanoi', 'Hue', 'Hanoi', 'Da Nang', 'Hue', 'Vinh'], 'v': range(6)})")
    r = sb.run("df['city'] = pd.to_numeric(df['city'], errors='coerce')")
    assert r.ok and len(r.data_warnings) == 1
    assert "df['city'] changed object -> float64 and 100% of the rows became missing" in r.data_warnings[0]


def test_flag_off_means_no_check(make_box):
    sb = make_box(CFG.replace(data_guard=False))
    sb.run("df = pd.DataFrame({'city': ['Hanoi', 'Hue', 'Hanoi', 'Da Nang', 'Hue', 'Vinh']})")
    r = sb.run("df['city'] = pd.to_numeric(df['city'], errors='coerce').fillna(0)")
    assert r.ok and r.data_warnings == []
    assert load_config(env={}).data_guard is False                 # default: behaviour of every evaluated run


def test_failed_step_and_odd_frames_never_break(make_box):
    sb = make_box()
    sb.run("df = pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']}); dup = pd.DataFrame([[1, 2]], columns=['a', 'a']);"
           " lists = pd.DataFrame({'l': [[1], [2]]}); empty = pd.DataFrame()")
    r = sb.run("df['b'] = pd.to_numeric(df['b'])")                 # raises: no warnings for a failed step
    assert not r.ok and r.data_warnings == []
    r = sb.run("dup['a'] = 'z'; lists['l'] = lists['l'].astype(str); empty['c'] = []")
    assert r.ok, r.error


def test_warning_survives_a_long_output():
    r = ExecResult(ok=True, stdout="x" * 5000, data_warnings=["df['a'] changed object -> float64 ..."])
    obs = format_observation(r, 300)
    assert obs.endswith("[data warning] df['a'] changed object -> float64 ...") and len(obs) < 500
