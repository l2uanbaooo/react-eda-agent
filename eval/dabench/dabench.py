"""InfiAgent-DABench (da-dev) adapter: sample, task text, answer extraction and the official scoring.

Kept apart from the 36 frozen tasks (eval/tasks.json, eval/checkers.py are not used or changed).
The agent runs unchanged (same prompts, loop and config); only the task content comes from DABench.
The pre-registered protocol is eval/dabench/PREREGISTRATION.md.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_REL = "external/dabench"                      # relative to cfg.datasets_dir (datasets/)
SAMPLE_FILE = HERE / "sample_ids.json"
SAMPLE_SEED = 42
SAMPLE_SIZE = 100
LEVELS = ("easy", "medium", "hard")
ANSWER_FORMAT_HEAD = ('a dict that maps every answer name below to its value written as a string exactly as '
                      'required, for example {"name_a": "1.23", "name_b": "some text"}. Answer names and required formats '
                      '(from the benchmark): ')
FORMAT_RE = re.compile(r"@(\w+)\[(.*?)\]")         # the official extract_format pattern


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_bench(datasets_dir: str | Path) -> tuple[dict[int, dict], dict[int, dict[str, str]]]:
    """questions by id, and labels by id as {answer name: value string}."""
    base = Path(datasets_dir) / DATA_REL
    questions = {q["id"]: q for q in read_jsonl(base / "da-dev-questions.jsonl")}
    labels = {x["id"]: {a[0]: a[1] for a in x["common_answers"]} for x in read_jsonl(base / "da-dev-labels.jsonl")}
    return questions, labels


def questions_sha256(datasets_dir: str | Path) -> str:
    return hashlib.sha256((Path(datasets_dir) / DATA_REL / "da-dev-questions.jsonl").read_bytes()).hexdigest()


# ----------------------------------------------------------------------------
# Sample: stratified by level, proportional allocation (largest remainder), fixed seed
# ----------------------------------------------------------------------------
def allocation(counts: dict[str, int], size: int) -> dict[str, int]:
    total = sum(counts.values())
    exact = {k: size * n / total for k, n in counts.items()}
    alloc = {k: int(v) for k, v in exact.items()}
    for k in sorted(counts, key=lambda k: (-(exact[k] - alloc[k]), LEVELS.index(k)))[: size - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def stratified_sample(questions: dict[int, dict], size: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> list[int]:
    by_level = {lv: sorted(i for i, q in questions.items() if q["level"] == lv) for lv in LEVELS}
    alloc = allocation({lv: len(ids) for lv, ids in by_level.items()}, min(size, len(questions)))
    rng = random.Random(seed)
    picked = []
    for lv in LEVELS:                                  # fixed order: the draw depends only on the seed
        picked += rng.sample(by_level[lv], alloc[lv])
    return sorted(picked)


def write_sample(datasets_dir: str | Path, path: Path | None = None) -> dict:
    path = path or SAMPLE_FILE
    questions, _ = load_bench(datasets_dir)
    ids = stratified_sample(questions)
    counts = {lv: sum(questions[i]["level"] == lv for i in ids) for lv in LEVELS}
    obj = {"benchmark": "InfiAgent-DABench da-dev (validation, public)", "seed": SAMPLE_SEED, "size": len(ids),
           "method": "stratified by level, proportional allocation (largest remainder), random.Random(seed).sample "
                     "per level in the order easy, medium, hard over sorted ids",
           "per_level": counts, "questions_sha256": questions_sha256(datasets_dir), "ids": ids}
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
    return obj


def load_sample(path: Path | None = None) -> dict:
    return json.loads((path or SAMPLE_FILE).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# Task text for the unchanged agent
# ----------------------------------------------------------------------------
def task_id(qid: int) -> str:
    return f"DAB_{qid:03d}"


def to_spec(q: dict):
    from agent import TaskSpec
    question = q["question"].strip()
    if (q.get("constraints") or "").strip():
        question += "\n\nConstraints: " + q["constraints"].strip()
    return TaskSpec(task_id(q["id"]), question, f"{DATA_REL}/da-dev-tables/{q['file_name']}",
                    ANSWER_FORMAT_HEAD + q["format"].strip())


# ----------------------------------------------------------------------------
# Answer extraction (pre-registered order) and the official comparison
# ----------------------------------------------------------------------------
def _as_text(v) -> str:
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float)):
        return repr(v) if isinstance(v, float) else str(v)
    return json.dumps(v, ensure_ascii=False)


def extract_answers(status: str, answer_found: bool, answer, final_text: str) -> tuple[dict[str, str], str]:
    """({name: value string}, source). Only a run that ended with FINAL has an answer (as in run_eval).
    1. `answer` is a dict -> its items (a leading '@' in a key is dropped);
    2. `answer` is a string with @name[value] -> parsed;
    3. the FINAL text with @name[value] -> parsed."""
    if status != "final":
        return {}, "none"
    if answer_found and isinstance(answer, dict):
        return {str(k).lstrip("@").strip(): _as_text(v) for k, v in answer.items()}, "answer_dict"
    if answer_found and isinstance(answer, str) and FORMAT_RE.search(answer):
        return dict(FORMAT_RE.findall(answer)), "answer_text"
    if FORMAT_RE.search(final_text or ""):
        return dict(FORMAT_RE.findall(final_text)), "final_text"
    return {}, "none"


def is_equal(response, label) -> bool:
    """The official rule (eval_closed_form.py): same string, or both numbers within 1e-6."""
    if response == label:
        return True
    try:
        return abs(float(response) - float(label)) < 1e-6
    except (TypeError, ValueError):
        return False


def score_question(predicted: dict[str, str], label: dict[str, str]) -> dict:
    """Only the label's names are scored (the benchmark's format text sometimes names more)."""
    correctness = {name: is_equal(predicted.get(name), value) for name, value in label.items()}
    missing = [n for n in label if n not in predicted]
    wrong = [n for n in label if n in predicted and not correctness[n]]
    if all(correctness.values()):
        error = None
    elif not predicted:
        error = "no_answer"
    elif missing:
        error = "missing_name"
    else:
        error = "wrong_value"
    return {"correct": all(correctness.values()), "correctness": correctness, "n_sub": len(label),
            "n_sub_correct": sum(correctness.values()), "missing": missing, "wrong": wrong, "error": error}
