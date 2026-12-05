"""Sandbox package: create_sandbox() picks the implementation from the config."""
from __future__ import annotations

from .base import ExecResult, Sandbox, SandboxError, format_observation, truncate_middle
from .docker_sandbox import DockerSandbox
from .subprocess_sandbox import SubprocessSandbox

__all__ = ["ExecResult", "Sandbox", "SandboxError", "DockerSandbox", "SubprocessSandbox",
           "create_sandbox", "sandbox_data_path", "format_observation", "truncate_middle"]


def sandbox_data_path(cfg, data_dir, relative: str) -> str:
    """Path of data_dir/relative as code inside the sandbox sees it (same rule as Sandbox.data_path)."""
    if cfg.sandbox_mode == "docker":
        return "/data/" + str(relative).replace("\\", "/").lstrip("/")
    from pathlib import Path
    return str(Path(data_dir).resolve() / relative)


def create_sandbox(cfg, data_dir, output_dir) -> Sandbox:
    """cfg.sandbox_mode == "docker" (mode A) or "subprocess" (mode B)."""
    if cfg.sandbox_mode == "docker":
        return DockerSandbox(cfg, data_dir, output_dir)
    if cfg.sandbox_mode == "subprocess":
        return SubprocessSandbox(cfg, data_dir, output_dir)
    raise SandboxError(f"unknown sandbox_mode {cfg.sandbox_mode!r}")
