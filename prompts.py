"""Prompt texts of the ReAct agent. English on purpose (more stable with Qwen);
the final Vietnamese report is produced in GD7.

Action format: every model reply is EITHER one ```python block OR a FINAL: line.
"""
from __future__ import annotations

import json
import re

SYSTEM_TEMPLATE = """You are a careful data analyst. You solve tasks by writing Python code that is executed in a sandbox, reading the output, and continuing.

EVERY reply must be exactly ONE of:
1. One or two sentences of reasoning, then ONE ```python code block. It will be executed and you will see the output.
2. A line starting with "FINAL:" followed by your conclusion, when the task is solved.
Never put a code block and FINAL: in the same reply. Never invent results: only state numbers you have seen printed.

SANDBOX
- Variables persist between code blocks. Already imported: pd (pandas 2.2), np, px (plotly.express), go (plotly.graph_objects).
- Load data with load_data(path, sheet=None): it handles csv/tsv/xlsx/json/parquet, separators and decimal commas. {sheet_rule}
- The data folder is read-only. No internet. Installed: pandas, numpy, scipy, scikit-learn, matplotlib, seaborn, plotly.
- Use print() to see values; keep output short (.head(), .shape, round()).
- Charts: build them with plotly and call save_fig(fig, "<name>"). Do not call fig.show().

ANSWER CONTRACT
- Before FINAL:, assign the result to the variable `answer` in a code block and print it, in exactly the requested format, using plain Python types (int, float, str, bool, list, dict).
- Then reply FINAL: with a short conclusion that quotes the numbers you computed.

ANALYSIS RULES
- Inspect the data first when needed (columns, dtypes, missing values, sample rows).
- Follow the task's definitions exactly (cleaning steps, filters, rounding, units).
- Correlation is not causation: never claim that one variable causes another from a correlation; name possible confounders."""

SHEET_RULES = {
    "first": "For Excel files, sheet=None returns the FIRST sheet; pass sheet=\"<name>\" for another one.",
    "largest": "For Excel files, sheet=None returns the largest sheet; pass sheet=\"<name>\" for another one.",
}

FORMAT_REMINDER = ("Your reply had no complete ```python code block and no line starting with FINAL:. "
                   "Reply with exactly ONE ```python code block, or with a line starting with FINAL:.")

# (pattern on the error line, hint). First match wins; checked in order.
ERROR_HINTS: list[tuple[str, str]] = [
    (r"^TimeoutError", "The code took too long (limit {timeout:g} s). Avoid Python loops over rows; "
                       "use vectorised pandas operations and work on aggregated data."),
    (r"^SandboxCrash|^MemoryError", "The process ran out of memory or crashed and all variables were lost. "
                                    "Reload the data and avoid building very large objects."),
    (r"^KeyError", "A column or key does not exist. Print df.columns.tolist() and use the exact name "
                   "(case, spaces, underscores)."),
    (r"^NameError", "A variable is not defined: a typo, or it was created in a step that failed or before "
                    "a sandbox restart. Re-create it in this code block."),
    (r"^(FileNotFoundError|DataLoadError)", "Use exactly the DATA FILE path given in the task with load_data()."),
    (r"^(ModuleNotFoundError|ImportError)", "Only pandas, numpy, scipy, scikit-learn, matplotlib, seaborn and "
                                            "plotly are installed and there is no internet."),
    (r"^(SyntaxError|IndentationError)", "Fix the syntax. Send one complete, correctly indented code block."),
    (r"^ParserError", "Wrong separator or decimal mark: read the file with load_data(path)."),
    (r"(could not convert|Unable to parse|invalid literal)", "A column contains text that is not a number or "
                                                             "date. Convert with pd.to_numeric(..., errors='coerce') "
                                                             "or pd.to_datetime(..., errors='coerce') and handle the NaN."),
    (r"^ValueError", "Check shapes, dtypes and argument values; print the intermediate objects before using them."),
    (r"^TypeError", "Check the dtypes (df.dtypes): object columns may mix numbers and text."),
    (r"^AttributeError", "Check the object type and the pandas 2.2 API (e.g. DataFrame.append was removed: "
                         "use pd.concat)."),
    (r"(Read-only file system|Permission denied)", "The data folder is read-only. Write files only with save_fig()."),
    (r"^ZeroDivisionError", "Guard against empty groups or zero denominators."),
]
DEFAULT_HINT = "Read the traceback, fix the root cause and keep the parts that already worked."


def system_prompt(sheet_policy: str) -> str:
    return SYSTEM_TEMPLATE.format(sheet_rule=SHEET_RULES[sheet_policy])


def task_prompt(question: str, data_path: str, answer_format: str, extra: str = "",
                profile_text: str | None = None) -> str:
    parts = [f"TASK: {question}",
             f"DATA FILE: {data_path}",
             f"REQUIRED ANSWER FORMAT: set the variable `answer` to {answer_format}."]
    if extra:
        parts.append(extra)
    if profile_text:
        parts.append("DATA PROFILE (computed automatically before you started; may be truncated):\n"
                     + profile_text)
    return "\n".join(parts)


def _type_names(values) -> str:
    return ", ".join(sorted({type(v).__name__ for v in values})) or "none"


def describe_answer(value) -> str:
    """F2 (answer_guard): type and shape of `answer` as the grader receives it
    (after the sandbox's JSON conversion: Series/DataFrame arrive as dicts)."""
    if isinstance(value, dict):
        keys = list(value)
        shown = repr(keys[:10]) + (f" ... (+{len(keys) - 10} more)" if len(keys) > 10 else "")
        return f"Python dict with {len(keys)} keys {shown}; value types: {_type_names(value.values())}"
    if isinstance(value, list):
        return f"Python list of length {len(value)}; element types: {_type_names(value)}"
    if isinstance(value, str):
        text = f"Python str of length {len(value)}"
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return text
        if isinstance(parsed, (dict, list)):
            return (f"{text}; it is JSON TEXT that encodes a {type(parsed).__name__}, "
                    f"not a Python {type(parsed).__name__} object")
        return text
    return f"Python {type(value).__name__}"


def answer_status(found: bool, value, guard: bool = False) -> str:
    if not found:
        return "`answer` is not set yet."
    shown = repr(value)
    status = f"`answer` is currently set to: {shown if len(shown) <= 300 else shown[:300] + ' ...'}"
    if guard:
        status += f"\nTYPE AND SHAPE of `answer`: {describe_answer(value)}"
    return status


_NEXT = ("Next: if the task is solved and `answer` holds the result in the required format, reply with a "
         "line starting with FINAL:. Otherwise send ONE ```python code block.")


def observation_prompt(observation: str, status: str) -> str:
    return f"OBSERVATION:\n{observation}\n\n{status}\n{_NEXT}"


def repeat_prompt(status: str) -> str:
    return ("You sent exactly the same code as in your previous step. It was NOT run again; its output is "
            f"shown above.\n{status}\n{_NEXT} Do not send the same code again.")


HINT_V2_TEXT_IN_NUMERIC_OP = (
    "A DataFrame-wide numeric operation (corr(), mean(), sum(), describe...) met a text column. Do NOT convert "
    "the text columns. Select the numeric columns first, e.g. df.select_dtypes('number').corr(), or pass "
    "numeric_only=True. Use pd.to_numeric(..., errors='coerce') only on a column that should really be numeric.")


def error_hint(error: str | None, timeout_s: float, v2: bool = False) -> str:
    """v2 (flag error_hint_v2): the 'could not convert string to float' error gets a hint that
    distinguishes a whole-frame operation on text columns from a column that should be numeric."""
    err = error or ""
    if v2 and re.search(r"could not convert string to float", err):
        return HINT_V2_TEXT_IN_NUMERIC_OP
    for pattern, hint in ERROR_HINTS:
        if re.search(pattern, err):
            return hint.format(timeout=timeout_s)
    return DEFAULT_HINT


def lesson(step: int, error: str | None, hint: str) -> str:
    err = (error or "unknown error").splitlines()[0][:160]
    return f"step {step}: {err} -> {hint}"


def fix_prompt(code: str, error: str | None, traceback_tail: str, attempt: int, max_retries: int,
               hint: str, lessons: list[str], state_lost: bool) -> str:
    code_shown = code if len(code) <= 1500 else code[:1500] + "\n# ... (truncated)"
    parts = [f"The code failed (fix attempt {attempt} of {max_retries}).",
             f"ERROR: {error}"]
    if traceback_tail:
        parts.append(f"TRACEBACK (last lines):\n{traceback_tail}")
    parts.append(f"FAILED CODE:\n```python\n{code_shown}\n```")
    if state_lost:
        parts.append("The sandbox was restarted: ALL variables are gone; reload the data first.")
    parts.append(f"HINT: {hint}")
    if lessons:
        parts.append("LESSONS FROM EARLIER ERRORS IN THIS TASK (do not repeat them):\n"
                     + "\n".join(f"- {x}" for x in lessons))
    parts.append("Reply with ONE corrected ```python code block. Fix the cause; do not repeat the same mistake.")
    return "\n".join(parts)


SELF_CHECK_TEMPLATE = """SELF-CHECK (asked once per task): before finishing, re-read the task and verify your work.

TASK (verbatim): {question}
REQUIRED ANSWER FORMAT: set the variable `answer` to {answer_format}.{extra}
{status}

Check every point:
1. Each explicit requirement of the task is satisfied by the code you ran: which file, sheet or rules to use; filters and cleaning steps; definitions (for example missing versus invalid); which rows a statistic is computed on; rounding.
2. Each value in `answer` was computed by code whose output you saw. No value was typed by hand or guessed.
3. `answer` has exactly the required format and Python type (for example a dict, not a JSON string) with the requested keys.
4. Every action the task requires was done (for example saving the chart with save_fig).
If anything is wrong or not verified, send ONE ```python code block that fixes it and assigns `answer` again.
If everything is correct, reply FINAL: with your conclusion."""


def self_check_prompt(question: str, answer_format: str, extra: str, status: str) -> str:
    """Built ONLY from the task statement and the agent's own current `answer`."""
    return SELF_CHECK_TEMPLATE.format(question=question, answer_format=answer_format,
                                      extra=f"\n{extra}" if extra else "", status=status)


def history_summary(lines: list[str]) -> str:
    return ("EARLIER STEPS (summarised to save space; variables created by successful steps still exist):\n"
            + "\n".join(lines))


# ----------------------------------------------------------------------------
# Chat (config.chat_mode, app only, not evaluated): the TASK text of one message in a
# conversation. The agent loop, system prompt and observations are the evaluated ones.
# ----------------------------------------------------------------------------
CHAT_ANSWER_FORMAT = ("a JSON-compatible value with the result of the NEW message (a number, a short dict, or a list "
                      "of records for a table)")
# Revised after the first live chat (qwen3.6, titanic, message 3): the model read OUTPUT_DIR as an environment
# variable, wrote to /tmp/output (not offered to the user) and skipped the chart part of the message.
CHAT_EXTRA = ("Do every part the message asks for (numbers, chart, file). Write the FINAL: text in Vietnamese, "
              "quoting the key numbers exactly as your code printed them. A chart: build it with plotly and save it "
              "with save_fig(fig, 'name'). A file for the user: write it into the folder held by the Python variable "
              "OUTPUT_DIR, which already exists in the session (not an environment variable), e.g. "
              "df.to_csv(OUTPUT_DIR + '/name.csv', index=False). Never write into the data folder (read-only).")
CHAT_TEMPLATE = """This is message {turn} of a conversation with a user about the data file below. The Python session is the SAME one as in the earlier messages: the variables listed below still exist, so reuse them instead of reloading or recomputing.
{history}
{variables}
NEW MESSAGE FROM THE USER (answer only this one, in as few steps as possible): {message}
If the message refers to something earlier ("that chart", "the cleaned data", "do the same for ..."), use the matching variable or redo that step."""


# ----------------------------------------------------------------------------
# multi_file (app only, not evaluated): other files of the same folder offered to the agent
# ----------------------------------------------------------------------------
MULTI_FILE_HEAD = ("OTHER DATA FILES in the same folder (the DATA FILE above is the main one). Load them with "
                   "load_data(path) when the task needs them, and join or compare them with the main file: find the "
                   "key column(s) first, and print the row counts before and after every merge.")


def multi_file_text(files: list[tuple[str, str]], short: bool = False) -> str:
    """files: (path inside the sandbox, short profile). short=True: paths only (chat messages after the first)."""
    if not files:
        return ""
    if short:
        return MULTI_FILE_HEAD + "\n" + "\n".join(f"- {p}" for p, _ in files)
    return MULTI_FILE_HEAD + "\n" + "\n".join(f"- {p}\n{prof.strip()}" for p, prof in files)


# ----------------------------------------------------------------------------
# plan_review (app only, not evaluated): one call that proposes the analysis plan the user then edits
# ----------------------------------------------------------------------------
PLAN_SYSTEM = ("You plan exploratory data analyses. You write plans, never code. "
               "Always write the plan in Vietnamese (column names stay as they are).")
PLAN_TEMPLATE = """Propose a plan of 3 to 5 analysis steps for the data below. Write it in Vietnamese, one step per line, numbered "1.", "2.", ... Each step names what to compute or plot and with which columns. No code, no introduction, no conclusion.
USER REQUEST: {request}
DATA FILE: {file}
DATA PROFILE (may be truncated):
{profile}{other}"""


def plan_messages(file: str, profile: str, request: str | None, other: str = "") -> list[dict]:
    text = PLAN_TEMPLATE.format(request=(request or "").strip() or "(none: a general exploratory analysis)",
                                file=file, profile=profile, other=("\n" + other) if other else "")
    return [{"role": "system", "content": PLAN_SYSTEM}, {"role": "user", "content": text}]


PLAN_REQUEST_VI = "Làm theo kế hoạch đã được người dùng duyệt dưới đây, theo đúng thứ tự:\n{plan}"


def chat_question(turn: int, message: str, history: list[tuple[str, str, bool]], variables: list[str]) -> str:
    """history: (user message, short answer, in_memory) oldest first; in_memory=False for context that
    came from an earlier separate run (report / quick question), whose variables do not exist here."""
    if history:
        lines = ["EARLIER MESSAGES (oldest first; answers shortened):"]
        for i, (q, a, in_memory) in enumerate(history, 1):
            note = "" if in_memory else " [from a separate earlier run: its variables are NOT in memory]"
            lines += [f"Q{i}{note}: {q}", f"A{i}: {a}"]
        hist = "\n".join(lines)
    else:
        hist = "EARLIER MESSAGES: none."
    if variables:
        var = "VARIABLES IN MEMORY (created by earlier messages):\n" + "\n".join(f"- {v}" for v in variables)
    else:
        var = "VARIABLES IN MEMORY: none yet (load the data with load_data)."
    return CHAT_TEMPLATE.format(turn=turn, history=hist, variables=var, message=message)


# ----------------------------------------------------------------------------
# Open mode (GD7): only a file is given. Phase 1 = the normal ReAct loop with
# this EDA task; phase 2 = ONE LLM call that writes the report (no code run).
# Fixed before the first open-mode run (eval/judge_rubric.md); do not tune.
# ----------------------------------------------------------------------------
OPEN_EDA_QUESTION = """Carry out an exploratory data analysis (EDA) of this file. Nobody has asked a specific question: decide yourself what is worth checking. Cover these points, in this order, one code block per step:
1. Overview: number of rows and columns, every sheet (for Excel files, look at each sheet), column names, data types, and format problems (numbers or dates stored as text, decimal commas, mixed types).
2. Data quality: missing values per column, exact duplicate rows, invalid values (impossible numbers, invalid or inconsistently formatted dates, inconsistent spellings of categories). Decide how to handle each problem, apply it to a cleaned copy of the data, and print how many rows or values each step changed.
3. Descriptive statistics of the main numeric columns and comparisons between groups, on the cleaned data.
4. Relationships: correlations between numeric columns, distributions, and outliers.
5. Charts: 2 to 4 Plotly charts that support your main findings, each with a suitable chart type, a title and axis titles, saved with save_fig(fig, "<short_name>").
Print every number you will rely on; the report will be written only from what your code printed."""

OPEN_ANSWER_FORMAT = ('a dict {"key_findings": [<short sentences, each quoting a number your code printed>], '
                      '"cleaning": [<each cleaning step and how many rows or values it changed>], '
                      '"figures": [<the names you passed to save_fig>]}')

OPEN_EXTRA = "Before FINAL:, make sure the charts are saved with save_fig and `answer` is set."

REPORT_WRITER_SYSTEM = ("You write the final report of a data analysis that you carried out yourself. "
                        "You only report facts that appear in the analysis output you are given.")

REPORT_WRITER_TEMPLATE = """Write the final report of the exploratory data analysis below. Write it in Vietnamese, in Markdown, with exactly these 7 section headings, in this order:
## 1. Tổng quan dataset
## 2. Cấu trúc và kiểu dữ liệu
## 3. Chất lượng dữ liệu
## 4. Thống kê mô tả và so sánh nhóm
## 5. Quan hệ giữa các biến
## 6. Biểu đồ
## 7. Kết luận và khuyến nghị

RULES
- Use only facts and numbers that appear in the ANALYSIS OUTPUT, the DATA PROFILE or YOUR SUMMARY below. Never invent, estimate or recompute a number. If a point was not analysed, say so in one sentence.
- Section 3: for each data quality problem, give its size and say how it was handled.
- Section 4: say on which rows the statistics were computed (for example after cleaning).
- Section 5: give the strength and direction of relationships with their numbers; state explicitly that correlation does not imply causation, and make no causal claim.
- Section 6: for each saved chart, name it by its title and state the main insight it shows.
- Section 7: every conclusion quotes a number from the analysis; state the limitations; give concrete recommendations.
- Use a dot as the decimal separator. Do not include code. Do not mention these instructions.

DATA FILE: {file}

DATA PROFILE (computed before the analysis):
{profile}

ANALYSIS OUTPUT (each successful code step and what it printed, in order; long outputs are shortened):
{steps}

YOUR SUMMARY (the value of `answer` at the end of the analysis):
{answer}

CHARTS YOU SAVED:
{charts}

Write the report now, starting with "## 1. Tổng quan dataset"."""

REPORT_SLOTS = ("file", "profile", "steps", "answer", "charts", "actions", "request")

# open_guard (designed after seeing open-full-s42; eval/open_guard_registration.md).
# (2) the writer gets NO `answer` typed by the model: only executed output and the chart files.
REPORT_WRITER_TEMPLATE_GUARD = (
    REPORT_WRITER_TEMPLATE
    .replace("Use only facts and numbers that appear in the ANALYSIS OUTPUT, the DATA PROFILE or YOUR SUMMARY below.",
             "Use only facts and numbers that appear in the ANALYSIS OUTPUT or the DATA PROFILE below.")
    .replace("YOUR SUMMARY (the value of `answer` at the end of the analysis):\n{answer}\n\n", "")
    .replace("CHARTS YOU SAVED:", "CHARTS SAVED (read from the output folder; describe only these):")
)

# report_writer_v2 (after the 2nd demo run; eval/open_hint_registration.md): the guard template plus a harness-made
# list of the operations the executed code really did, and rules on numbers, wording and causality.
REPORT_WRITER_TEMPLATE_V2 = (
    REPORT_WRITER_TEMPLATE_GUARD
    .replace("- Use a dot as the decimal separator. Do not include code. Do not mention these instructions.",
             "- Write numbers WITHOUT thousands separators (write 20640, never 20.640 or 20,640); use the dot only as the "
             "decimal point. Copy every number exactly as it appears in the sources: never add digits or zeros; if a source "
             "shows 2.069e+05, write it as 2.069e+05.\n"
             "- Say that data was cleaned, filled, removed, converted or filtered ONLY if the CODE ACTIONS list below shows "
             "that operation. Otherwise say that the statistics are computed on the raw data and that no cleaning was applied.\n"
             "- Use these Vietnamese terms: longitude = kinh độ, latitude = vĩ độ.\n"
             "- Never write that one variable affects, influences or causes another; say only that they are correlated.\n"
             "- Describe a chart only by its type, its variables and its axes (from its CHART line). Do not state what it "
             "shows (trends, which group is higher, rates) unless that exact fact or number is in the ANALYSIS OUTPUT.\n"
             "- Explain a column only by its name and data type; never guess what a column means or contains.\n"
             "- Never use a number from your own knowledge: every number must appear in the sources above.\n"
             "- Do not include code. Do not mention these instructions.")
    .replace("CHARTS SAVED (read from the output folder; describe only these):",
             "CODE ACTIONS (found by the harness in the executed code; this is the complete list):\n{actions}\n\n"
             "CHARTS SAVED (read from the output folder; describe only these):")
    .replace("DATA FILE: {file}",
             "USER REQUEST (answer it FIRST in section 7, using only the sources below; if the sources do not contain "
             "the answer, say so in one sentence and do not guess):\n{request}\n\nDATA FILE: {file}")
)

OPEN_USER_REQUEST_TASK = ("\n\nADDITIONAL REQUEST FROM THE USER (do the 5 EDA points above AND this; run code that "
                          "answers it, and print the numbers you rely on):\n{request}")

OPEN_GUARD_REFUSAL = ("FINAL refused by the harness: so far {n_ok} code steps ran successfully (at least {need_ok} are "
                      "required) and {n_fig} charts were saved with save_fig (at least {need_fig} are required). "
                      "The analysis is not finished. Continue with ONE ```python code block.")

INCOMPLETE_REPORT_VI = """# Phân tích chưa hoàn tất

Pha phân tích kết thúc với trạng thái `{status}` sau {steps}/{max_steps} bước: {n_ok} bước code chạy thành công, {n_fig} biểu đồ đã lưu.
Báo cáo 7 mục không được viết vì phân tích chưa hoàn tất; không có kết luận nào được rút ra từ lần chạy này.
"""


OPEN_GUARD_V2_REFUSAL = """FINAL refused by the harness: only {n_fig} chart(s) were saved with save_fig; at least {need} are required, and the names listed in `answer` do not count (nothing is saved until save_fig runs).
Do NOT send your previous code again. Send ONE NEW ```python code block that creates the charts now, on the DataFrame you already loaded, for example:
```python
import plotly.express as px
num = <your_dataframe>.select_dtypes('number')
fig1 = px.histogram(num, x=num.columns[0], title='Distribution of ' + num.columns[0])
fig1.update_layout(xaxis_title=num.columns[0], yaxis_title='count')
save_fig(fig1, 'distribution_1')
fig2 = px.scatter(num, x=num.columns[0], y=num.columns[1], title=num.columns[0] + ' vs ' + num.columns[1])
save_fig(fig2, 'scatter_1')
```
Choose chart types and columns that support your findings (line for time, bar for groups, histogram/box for distributions, scatter for relationships), with a title and axis titles. After the charts are saved, reply FINAL:."""


def open_guard_v2_refusal(n_fig: int, need: int) -> str:
    return OPEN_GUARD_V2_REFUSAL.format(n_fig=n_fig, need=need)


def open_guard_refusal(n_ok: int, need_ok: int, n_fig: int, need_fig: int) -> str:
    return OPEN_GUARD_REFUSAL.format(n_ok=n_ok, need_ok=need_ok, n_fig=n_fig, need_fig=need_fig)


def report_writer_messages(file: str, profile: str, steps: str, answer: str, charts: str,
                           guard: bool = False, actions: str | None = None,
                           request: str | None = None) -> list[dict]:
    """Phase 2 prompt. Slots are filled in ONE pass (no str.format: the data contains braces,
    and a value that happens to contain "{steps}" must not be substituted again).
    guard=True: the open_guard template, which has no {answer} slot.
    actions is not None: the v2 template (with the harness-made CODE ACTIONS list)."""
    values = dict(zip(REPORT_SLOTS, (file, profile, steps, answer, charts, actions or "",
                                                    request or "(none)")))
    template = (REPORT_WRITER_TEMPLATE_V2 if actions is not None
                else REPORT_WRITER_TEMPLATE_GUARD if guard else REPORT_WRITER_TEMPLATE)
    text = re.sub(r"\{(" + "|".join(REPORT_SLOTS) + r")\}", lambda m: values[m.group(1)], template)
    return [{"role": "system", "content": REPORT_WRITER_SYSTEM}, {"role": "user", "content": text}]
