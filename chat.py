"""Chat (config.chat_mode, app only, not evaluated): follow-up questions on ONE persistent sandbox session.

Each message runs the unchanged ReActAgent loop (system prompt, observations, retries as evaluated) on the SAME
sandbox, so variables made by earlier messages still exist. Only the task text differs (prompts.chat_question):
earlier messages with short answers, and the variables in memory (read from the sandbox before every message).

A session belongs to one data file. stop() ends it (agent stopped at its next LLM call, running code killed,
container closed); sessions idle for cfg.chat_idle_minutes are closed by reap_idle() (a daemon thread in the app).
"""
from __future__ import annotations

import atexit
import html
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import notebook
import open_mode
import prompts as P
from agent import JsonlLogger, ReActAgent
from data import profile_file
from llm import LLMError
from sandbox import create_sandbox

MAX_MESSAGE = 1000
HISTORY_MAX_CHARS = 2500        # earlier messages kept in the task text (oldest dropped first)
ANSWER_MAX_CHARS = 300          # one earlier answer, shortened
MAX_VARIABLES = 25
VARS_MARK = "__EDA_CHAT_VARS__"
BASE_NAMES = {"pd", "np", "px", "go", "load_data", "save_fig", "DATA_DIR", "OUTPUT_DIR", "answer"}
# Run inside the sandbox before every message: one JSON line describing the user's variables. Defines nothing.
INSPECT_CODE = """(lambda _g: print(%r + __import__('json').dumps([
    [k, (lambda v: (f"DataFrame {v.shape[0]}x{v.shape[1]}, columns: {list(map(str, v.columns[:15]))}"
                    + (' ...' if v.shape[1] > 15 else '')) if hasattr(v, 'columns') and hasattr(v, 'shape')
         else f"Series, length {len(v)}" if type(v).__name__ == 'Series'
         else 'plotly Figure' if hasattr(v, 'to_plotly_json')
         else f"array, shape {v.shape}" if hasattr(v, 'shape')
         else f"{type(v).__name__}, length {len(v)}" if isinstance(v, (list, dict, tuple, set))
         else f"function" if callable(v)
         else f"{type(v).__name__} = {repr(v)[:60]}")(v)]
    for k, v in list(_g.items())
    if not k.startswith('_') and k not in %r and type(v).__name__ != 'module'][-%d:])))(globals())
""" % (VARS_MARK, sorted(BASE_NAMES), MAX_VARIABLES)


class StopRequested(LLMError):
    """Raised instead of an LLM call once stop() was asked for (the agent ends with status llm_error)."""


class StoppableLLM:
    """The LLM call runs in its own thread; stop() makes chat() return at once (StopRequested). The abandoned
    HTTP request finishes in the background and its reply is dropped."""

    def __init__(self, llm, stop: threading.Event, poll_s: float = 0.2):
        self.llm, self.stop, self.poll_s = llm, stop, poll_s

    def chat(self, messages, num_predict=None, overrides=None):
        if self.stop.is_set():
            raise StopRequested("stopped by the user")
        box: dict = {}

        def call():
            try:
                box["out"] = self.llm.chat(messages, num_predict=num_predict, overrides=overrides)
            except BaseException as e:                                    # noqa: BLE001 - re-raised below
                box["err"] = e
        worker = threading.Thread(target=call, daemon=True, name="chat-llm")
        worker.start()
        while worker.is_alive():
            if self.stop.wait(self.poll_s):
                raise StopRequested("stopped by the user")
        if "err" in box:
            raise box["err"]
        if self.stop.is_set():
            raise StopRequested("stopped by the user")
        return box["out"]


@dataclass
class Turn:
    n: int
    message: str
    status: str = "running"        # running | final | stopped | max_steps | retry_exhausted | llm_error | ...
    answer_found: bool = False
    answer: object = None
    final_text: str = ""
    steps: int = 0
    n_exec: int = 0
    n_exec_errors: int = 0
    duration_s: float = 0.0
    error: str | None = None
    log_path: Path | None = None
    figures: list = field(default_factory=list)      # json paths of charts saved during this message
    files: list = field(default_factory=list)        # other files written to OUTPUT_DIR during this message
    grounding: dict = field(default_factory=dict)
    progress: list = field(default_factory=list)     # live lines for the app
    tables: list = field(default_factory=list)       # [(variable, description, {'columns','data'})] new/changed DataFrames

    def short_answer(self) -> str:
        if self.status == "stopped":
            return "(dừng giữa chừng, không có câu trả lời)"
        text = self.final_text.strip()
        if self.answer_found:
            text += " | answer = " + json.dumps(self.answer, ensure_ascii=False, default=str)
        text = " ".join(text.split()) or f"(không trả lời được: {self.status})"
        return text if len(text) <= ANSWER_MAX_CHARS else text[:ANSWER_MAX_CHARS - 3] + "..."


TABLE_MARK = "__EDA_CHAT_TABLE__"
TABLE_ROWS, TABLE_COLS, MAX_TABLES = 50, 30, 2


def changed_frames(before: list[str], after: list[str]) -> list[tuple[str, str]]:
    """DataFrames that are new after a message or whose shape/columns changed (newest last, at most MAX_TABLES)."""
    old = dict(v.split(": ", 1) for v in before if ": " in v)
    out = []
    for v in after:
        name, desc = v.split(": ", 1) if ": " in v else (v, "")
        if desc.startswith("DataFrame") and name.isidentifier() and old.get(name) != desc:
            out.append((name, desc))
    return out[-MAX_TABLES:]


def parse_table(stdout: str) -> dict | None:
    for line in (stdout or "").splitlines():
        if line.startswith(TABLE_MARK):
            try:
                obj = json.loads(line[len(TABLE_MARK):])
                return {"columns": [str(c) for c in obj["columns"]], "data": obj["data"]}
            except (ValueError, TypeError, KeyError):
                return None
    return None


def parse_variables(stdout: str) -> list[str]:
    for line in (stdout or "").splitlines():
        if line.startswith(VARS_MARK):
            try:
                return [f"{k}: {d}" for k, d in json.loads(line[len(VARS_MARK):])]
            except (ValueError, TypeError):
                return []
    return []


def trim_history(history: list[tuple[str, str, bool]], max_chars: int = HISTORY_MAX_CHARS) -> list[tuple[str, str, bool]]:
    """Newest messages kept; the oldest are dropped until the text fits."""
    kept, size = [], 0
    for q, a, mem in reversed(history):
        size += len(q) + len(a) + 20
        if kept and size > max_chars:
            break
        kept.append((q[:ANSWER_MAX_CHARS], a, mem))
    return list(reversed(kept))


def _files(out_dir: Path) -> dict[Path, float]:
    if not out_dir.is_dir():
        return {}
    return {p: p.stat().st_mtime for p in out_dir.iterdir() if p.is_file() and not p.is_symlink()}


def highlight_html(text: str, tokens: list[str]) -> tuple[str, int]:
    """Answer text as safe HTML with the ungrounded numbers marked (same marking as report.html)."""
    import report
    body = html.escape(text or "").replace("\n", "<br>")
    return report.mark_ungrounded(body, tokens)


class ChatSession:
    def __init__(self, cfg, llm, data_dir: str | Path, data_rel: str, runs_dir: str | Path | None = None,
                 seed: list[tuple[str, str]] | None = None, clock=time.monotonic,
                 other_rels: list[str] | None = None):
        if not cfg.chat_mode:
            raise ValueError("chat needs cfg.chat_mode=True (app only)")
        self.cfg = cfg.replace(datasets_dir=str(Path(data_dir)), max_steps=cfg.chat_max_steps)
        self.data_dir, self.data_rel = Path(data_dir), data_rel
        self.id = f"chat-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.run_dir = Path(runs_dir or cfg.runs_dir) / self.id
        self.out_dir = self.run_dir / "outputs"
        self.stop_event = threading.Event()
        self.llm = StoppableLLM(llm, self.stop_event)
        self.seed = [(q, a, False) for q, a in (seed or [])]
        self.others = open_mode.other_files(self.cfg, self.data_dir, other_rels)   # [] unless cfg.multi_file
        self.turns: list[Turn] = []
        self.clock = clock
        self.last_active = clock()
        self.busy = threading.Lock()
        self._pending = threading.Event()       # set from ask_async() until its thread ends
        self.closed = False
        self.sandbox = None
        self.thread: threading.Thread | None = None
        self.profile: str | None = None
        self._source: list[str] = []                # printed output of the session, for the number check
        self._vars: list[str] | None = None          # variables after the last message (nothing runs in between)

    # ---- lifecycle ----
    def start(self) -> "ChatSession":
        open_mode.prepare_manifest(self.run_dir, self.cfg)
        self.sandbox = create_sandbox(self.cfg, self.data_dir, self.out_dir).start()
        if self.cfg.profiling:
            self.profile = profile_file(self.data_dir / self.data_rel, max_chars=self.cfg.profile_max_chars)
            self._source.append(self.profile)
        register(self)
        return self

    def close(self) -> None:
        self.closed = True
        if self.sandbox is not None:
            try:
                self.sandbox.close()
            except Exception:                                   # noqa: BLE001 - closing must never raise
                pass
        unregister(self)

    def stop(self) -> None:
        """Stop the running message (if any) and end the session: the variables are lost."""
        self.stop_event.set()
        if self.sandbox is not None:
            try:
                self.sandbox._kill_hard()                        # running code ends now (WorkerDied in the agent)
            except Exception:                                   # noqa: BLE001
                pass
        if not self.is_running():
            self.close()

    def is_running(self) -> bool:
        return self.busy.locked() or self._pending.is_set()

    def idle_s(self) -> float:
        return 0.0 if self.is_running() else self.clock() - self.last_active

    # ---- one message ----
    def variables(self) -> list[str]:
        res = self.sandbox.run(INSPECT_CODE, timeout=20)
        return parse_variables(res.stdout) if res.ok else []

    def task_text(self, message: str, variables: list[str]) -> str:
        history = self.seed + [(t.message, t.short_answer(), True) for t in self.turns if t.status != "running"]
        return P.chat_question(len(self.turns) + 1, message, trim_history(history), variables)

    def ask(self, message: str, on_event=None) -> Turn:
        """Run one message to the end (blocking). Use ask_async() from the app."""
        message = (message or "").strip()[:MAX_MESSAGE]
        if not message:
            raise ValueError("empty message")
        if self.closed or self.stop_event.is_set():
            raise RuntimeError("session closed")
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("a message is still running")
        turn = Turn(n=len(self.turns) + 1, message=message)
        self.turns.append(turn)
        try:
            self._run(turn, on_event)
        finally:
            self.last_active = self.clock()
            self.busy.release()
            if self.stop_event.is_set():
                turn.status = "stopped"
                self.close()
        return turn

    def ask_async(self, message: str, on_event=None) -> threading.Thread:
        self._pending.set()
        self.thread = threading.Thread(target=self._ask_quietly, args=(message, on_event), daemon=True)
        self.thread.start()
        return self.thread

    def _ask_quietly(self, message, on_event):
        try:
            self.ask(message, on_event)
        except Exception as e:                                  # noqa: BLE001 - shown in the app, never lost
            if self.turns and self.turns[-1].status == "running":
                self.turns[-1].status, self.turns[-1].error = "error", f"{type(e).__name__}: {e}"
        finally:
            self._pending.clear()
            if self.stop_event.is_set() and not self.closed:
                self.close()

    def _run(self, turn: Turn, on_event) -> None:
        before = _files(self.out_dir)
        variables = self._vars if self._vars is not None else self.variables()
        self._vars = None                            # stale if this message fails half-way
        question = self.task_text(turn.message, variables)
        turn.log_path = self.run_dir / "logs" / f"turn{turn.n:02d}.jsonl"

        def relay(rec):
            if on_event:
                on_event(turn, rec)

        logger = JsonlLogger(turn.log_path, on_event=relay, run_id=self.id, task_id=f"turn{turn.n:02d}",
                             config_hash=self.cfg.config_hash(), experiment_hash=self.cfg.experiment_hash(),
                             sandbox=self.cfg.sandbox_mode, model=self.cfg.model)
        try:
            agent = ReActAgent(self.cfg, self.llm, self.sandbox, logger)
            first = not self.turns[:-1]
            profile = self.profile if first else None                 # the profile only with the first message
            extra = P.CHAT_EXTRA + ("\n" + P.multi_file_text(self.others, short=not first) if self.others else "")
            res = agent.run(question, self.sandbox.data_path(self.data_rel), P.CHAT_ANSWER_FORMAT, extra, profile)
        finally:
            logger.close()
        turn.status = "stopped" if self.stop_event.is_set() else res.status
        turn.answer_found, turn.answer, turn.final_text = res.answer_found, res.answer, res.final_text
        turn.steps, turn.n_exec, turn.n_exec_errors = res.steps, res.n_exec, res.n_exec_errors
        turn.duration_s, turn.error = res.duration_s, res.error
        after = _files(self.out_dir)
        changed = sorted(p for p, m in after.items() if before.get(p) != m)
        turn.figures = [p for p in changed if p.suffix == ".json" and p.with_suffix(".html") in after]
        turn.files = [p for p in changed if p not in turn.figures and not (p.suffix == ".html" and p.with_suffix(".json") in after)]
        if not self.stop_event.is_set():
            self._vars = self.variables()
            for name, desc in changed_frames(variables, self._vars):
                peek = self.sandbox.run(f"print({TABLE_MARK!r} + {name}.head({TABLE_ROWS}).iloc[:, :{TABLE_COLS}]"
                                       ".to_json(orient='split', date_format='iso', default_handler=str))", timeout=20)
                table = parse_table(peek.stdout) if peek.ok else None
                if table:
                    turn.tables.append((name, desc, table))
        printed = [s["stdout"] for s in notebook.code_steps(notebook.read_log(turn.log_path)) if s["ok"]]
        self._source += printed
        if res.answer_found:
            self._source.append(json.dumps(res.answer, ensure_ascii=False, default=str))
        if turn.final_text:
            turn.grounding = open_mode.grounding(turn.final_text, "\n".join(self._source))


# ----------------------------------------------------------------------------
# Open sessions of this process; idle ones are closed
# ----------------------------------------------------------------------------
_SESSIONS: dict[str, ChatSession] = {}
_LOCK = threading.Lock()
_REAPER: threading.Thread | None = None


def register(s: ChatSession) -> None:
    with _LOCK:
        _SESSIONS[s.id] = s


def unregister(s: ChatSession) -> None:
    with _LOCK:
        _SESSIONS.pop(s.id, None)


def open_sessions() -> list[ChatSession]:
    with _LOCK:
        return list(_SESSIONS.values())


def reap_idle() -> list[str]:
    """Close every session idle longer than its cfg.chat_idle_minutes. Returns the closed ids."""
    closed = []
    for s in open_sessions():
        if not s.is_running() and s.idle_s() > s.cfg.chat_idle_minutes * 60:
            s.close()
            closed.append(s.id)
    return closed


def start_reaper(every_s: float = 30.0) -> None:
    global _REAPER
    with _LOCK:
        if _REAPER is not None and _REAPER.is_alive():
            return

        def loop():
            while True:
                time.sleep(every_s)
                reap_idle()
        _REAPER = threading.Thread(target=loop, daemon=True, name="chat-reaper")
        _REAPER.start()


@atexit.register
def _close_all() -> None:
    for s in open_sessions():
        s.close()
