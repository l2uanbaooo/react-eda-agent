"""The ONE configuration file of the project.

Every field can be overridden with an environment variable named EDA_<FIELD>
(upper case), e.g. in PowerShell:
    $env:EDA_OLLAMA_URL = "https://xxxx.trycloudflare.com"
    $env:EDA_SANDBOX_MODE = "subprocess"
Switching mode A (local Docker + Kaggle LLM) / mode B (all on Kaggle) is only
a matter of EDA_SANDBOX_MODE and EDA_OLLAMA_URL.

config_hash() is written into every log line so results can be traced back
to the exact settings that produced them.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SANDBOX_MODES = ("docker", "subprocess")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_TYPES = {"str": str, "int": int, "float": float, "bool": bool}
# Fields that never change what the agent does (where things are / how to reach them).
INFRA_FIELDS = {"ollama_url", "datasets_dir", "runs_dir", "llm_connect_timeout_s", "llm_read_timeout_s",
                "llm_max_retries", "llm_backoff_base_s", "sandbox_start_timeout_s",
                "eval_outage_wait_s", "eval_outage_checks", "chat_idle_minutes"}


@dataclass(frozen=True)
class Config:
    # ---- LLM: Ollama over HTTP (mode A: the Kaggle tunnel URL) ----
    ollama_url: str = "http://localhost:11434"
    model: str = "qwen2.5-coder:14b"
    judge_model: str = "qwen2.5:14b-instruct"
    temperature: float = 0.1
    judge_temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192
    num_predict: int = 1024
    keep_alive: str = "24h"
    llm_think: bool = False                # Qwen3/3.5/3.6 "thinking" trace off (llm.is_thinking_model); no effect on Qwen2.5
    time_budget_s: float = 0.0             # open mode: stop phase 1 after this many seconds (0 = no limit)
    llm_connect_timeout_s: float = 10.0
    llm_read_timeout_s: float = 120.0      # max silence between streamed chunks
    llm_max_retries: int = 4               # retries after the first attempt
    llm_backoff_base_s: float = 1.0        # waits 1, 2, 4, 8 s

    # ---- Sandbox ----
    sandbox_mode: str = "docker"           # docker (mode A) | subprocess (mode B)
    docker_image: str = "eda-sandbox:1.1"   # 1.1 = built with requirements-lock.txt constraints
    docker_memory: str = "2g"
    docker_cpus: str = "2"
    docker_pids_limit: int = 256
    docker_tmpfs_size: str = "256m"
    step_timeout_s: float = 60.0           # soft timeout inside the worker (state kept)
    hard_timeout_grace_s: float = 10.0     # then the host kills the worker (state lost)
    sandbox_start_timeout_s: float = 60.0
    max_stdout_chars: int = 200_000        # cap kept by the worker per step
    # Excel sheet returned by load_data(path) without sheet= INSIDE the sandbox.
    # "first" = same as pd.read_excel: the loader gives the agent no sheet hint in
    # any eval configuration; only pre-profiling lists the sheets (GD6 ablation).
    sandbox_default_sheet: str = "first"

    # ---- Agent (GD4) ----
    max_steps: int = 10                    # LLM calls per task
    max_retries: int = 3                   # consecutive fix attempts after a failed execution
    max_format_errors: int = 2             # consecutive replies without code/FINAL tolerated
    reflexion: bool = True
    profiling: bool = True
    obs_max_chars: int = 2000
    profile_max_chars: int = 6000
    history_keep_steps: int = 4            # recent steps kept verbatim; older ones summarised
    # GD6 fixes, each behind its own flag (OFF = behaviour of the ablation runs)
    self_check: bool = False               # F1: one self-check turn before the first FINAL
    # F2F3 (one flag): F2 type/shape of `answer` in every observation; F3 the 2nd
    # (and any later) repeated code block in a row is re-sampled once with
    # guard_resample_temperature and seed + guard_resample_seed_offset
    answer_guard: bool = False
    guard_resample_temperature: float = 0.7
    guard_resample_seed_offset: int = 1000

    # ---- Open mode (GD7): only a file is given; phase 1 EDA loop, phase 2 one writer call ----
    open_max_steps: int = 20               # phase 1 step limit (task runs keep max_steps)
    writer_num_predict: int = 3072         # phase 2 reply budget (tokens)
    writer_chars_per_token: float = 2.5    # conservative: phase 2 input must fit num_ctx - writer_num_predict
    # error_hint_v2 (designed after the first demo run, california_housing: corr() on a text column);
    # default OFF = hints of all evaluated runs; app.py turns it on. eval/open_hint_registration.md
    error_hint_v2: bool = False
    # report_writer_v2: phase-2 template with the harness-made CODE ACTIONS list (needs open_guard_lite); app only
    report_writer_v2: bool = False
    # open_guard_v2: FINAL refused until guard_v2_min_figures charts exist (max guard_v2_max_refusals times, then accepted
    # and flagged); no deadlock with the repeat guard; app only. eval/open_hint_registration.md
    open_guard_v2: bool = False
    # data_guard: after each step the worker flags columns a type conversion destroyed (S3); warning in the
    # observation, nothing blocked. Default OFF = all evaluated runs; app only. eval/open_hint_registration.md
    data_guard: bool = False
    guard_v2_min_figures: int = 2
    guard_v2_max_refusals: int = 3
    # open_guard (designed AFTER seeing open-full-s42; eval/open_guard_registration.md)
    open_guard: bool = False
    # open_guard_lite (after open-guard-s42): items (2)-(4) of open_guard WITHOUT the FINAL block
    open_guard_lite: bool = False
    guard_min_ok_steps: int = 4            # successful code executions before FINAL is accepted
    guard_min_figures: int = 2             # charts saved with save_fig before FINAL is accepted

    # ---- Chat (app only): follow-up questions on ONE persistent sandbox session (chat.py) ----
    # Each message runs the unchanged agent loop; only its task text carries the earlier turns and the variables in
    # memory (prompts.CHAT_*). Default OFF = every evaluated run; app.py turns it on. Not evaluated.
    chat_mode: bool = False
    chat_max_steps: int = 6                # agent steps per message
    chat_idle_minutes: float = 15.0        # a session idle this long is closed (its container stopped)
    # multi_file (app only): the task text also lists other files of the same folder (path + short profile) and allows
    # joining them; the first selected file stays the main one. Default OFF = every evaluated run. Not evaluated.
    multi_file: bool = False
    multi_file_max: int = 5                # other files listed at most
    multi_file_profile_chars: int = 1200   # short profile per other file
    # plan_review (app only): one LLM call proposes 3-5 analysis steps; the user edits them; the approved plan is
    # passed as the user's request. Default OFF = every evaluated run. Not evaluated.
    plan_review: bool = False

    # ---- Eval runner (GD5) ----
    eval_outage_wait_s: float = 60.0       # after an LLM outage: wait, then health-check
    eval_outage_checks: int = 5            # this many times before stopping the run (resume later)

    # ---- Paths ----
    datasets_dir: str = str(PROJECT_ROOT / "datasets")
    runs_dir: str = str(PROJECT_ROOT / "runs")

    def __post_init__(self) -> None:
        if self.sandbox_mode not in SANDBOX_MODES:
            raise ValueError(f"sandbox_mode must be one of {SANDBOX_MODES}, got {self.sandbox_mode!r}")
        if not self.ollama_url.startswith(("http://", "https://")):
            raise ValueError(f"ollama_url must start with http:// or https://, got {self.ollama_url!r}")
        if self.sandbox_default_sheet not in ("first", "largest"):
            raise ValueError("sandbox_default_sheet must be 'first' or 'largest'")
        if self.max_retries < 0 or self.max_steps < 1:
            raise ValueError("max_retries must be >= 0 and max_steps >= 1")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def config_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]

    def experiment_dict(self) -> dict:
        """Settings that can change results (infrastructure fields removed)."""
        return {k: v for k, v in self.to_dict().items() if k not in INFRA_FIELDS}

    def experiment_hash(self) -> str:
        """Same experiment = same hash, even with a new tunnel URL or another folder.
        eval/run_eval.py refuses to resume a run whose experiment hash differs."""
        blob = json.dumps(self.experiment_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]

    def prompt_char_budget(self) -> int:
        """Max characters of the prompt (~3 chars/token, room left for the reply)."""
        return int((self.num_ctx - self.num_predict) * 3)

    def replace(self, **changes) -> "Config":
        return dataclasses.replace(self, **changes)


def _parse(raw: str, typ: type, name: str):
    if typ is bool:
        s = raw.strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
        raise ValueError(f"EDA_{name.upper()}: not a boolean: {raw!r}")
    if typ is int:
        return int(raw)
    if typ is float:
        return float(raw)
    return raw.strip()


def load_config(env: dict | None = None, **overrides) -> Config:
    """Defaults <- environment variables EDA_* <- explicit keyword overrides."""
    env = os.environ if env is None else env
    values = {}
    for f in fields(Config):
        key = f"EDA_{f.name.upper()}"
        if env.get(key, "") != "":
            typ = f.type if isinstance(f.type, type) else _TYPES[str(f.type)]
            values[f.name] = _parse(env[key], typ, f.name)
    values.update(overrides)
    return Config(**values)
