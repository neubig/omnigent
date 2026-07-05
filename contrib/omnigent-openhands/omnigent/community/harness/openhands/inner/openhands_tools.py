"""Local OpenHands SDK tools used by the Omnigent community harness."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field

from openhands.sdk import Action, Observation, ToolDefinition
from openhands.sdk.tool import ToolExecutor, register_tool

_MAX_OUTPUT_CHARS = 24_000
_REGISTERED = False
_REGISTER_LOCK = threading.Lock()


def _truncate(text: str, *, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n\n[truncated {omitted} characters]"


def _workspace_root(conv_state: object | None) -> Path:
    workspace = getattr(conv_state, "workspace", None)
    working_dir = getattr(workspace, "working_dir", None)
    return Path(working_dir or os.getcwd()).resolve()


def _resolve_workspace_path(root: Path, path: str) -> Path:
    raw = Path(path).expanduser()
    target = raw if raw.is_absolute() else root / raw
    target = target.resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes workspace: {path}") from exc
    return target


class ShellAction(Action):
    """Run one shell command in the workspace."""

    command: str = Field(description="Shell command to execute in the workspace.")
    timeout: float = Field(
        default=60.0,
        ge=0.1,
        le=600.0,
        description="Maximum command runtime in seconds.",
    )


class ShellObservation(Observation):
    """Shell command output."""


class ShellExecutor(ToolExecutor[ShellAction, ShellObservation]):
    """Execute shell commands with subprocesses rooted in the workspace."""

    def __init__(self, working_dir: Path) -> None:
        self._working_dir = working_dir
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None

    def __call__(
        self,
        action: ShellAction,
        conversation=None,  # noqa: ARG002
    ) -> ShellObservation:
        env = os.environ.copy()
        try:
            process = subprocess.Popen(
                action.command,
                cwd=self._working_dir,
                env=env,
                shell=True,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return ShellObservation.from_text(str(exc), is_error=True)

        with self._lock:
            self._process = process

        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=action.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._terminate_process(process)
            stdout, stderr = process.communicate()
        finally:
            with self._lock:
                if self._process is process:
                    self._process = None

        parts = [f"$ {action.command}"]
        if stdout:
            parts.extend(["", stdout.rstrip()])
        if stderr:
            parts.extend(["", "[stderr]", stderr.rstrip()])
        parts.extend(["", f"[exit code: {process.returncode}]"])
        if timed_out:
            parts.append(f"[timed out after {action.timeout:g}s]")
        return ShellObservation.from_text(
            _truncate("\n".join(parts)),
            is_error=timed_out or process.returncode not in (0, None),
        )

    def interrupt(self) -> None:
        with self._lock:
            process = self._process
        if process is not None:
            self._terminate_process(process)

    @staticmethod
    def _terminate_process(process: subprocess.Popen[str]) -> None:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except OSError:
            process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                process.kill()


class ShellTool(ToolDefinition[ShellAction, ShellObservation]):
    """OpenHands SDK tool for shell commands."""

    @classmethod
    def create(cls, conv_state, **params) -> Sequence[ToolDefinition]:
        root = _workspace_root(conv_state)
        return [
            cls(
                description=(
                    "Run a shell command in the workspace. Use this for tests, "
                    "build commands, package-manager commands, and project "
                    "inspection. Each call runs one command and returns stdout, "
                    "stderr, and the exit code."
                ),
                action_type=ShellAction,
                observation_type=ShellObservation,
                executor=ShellExecutor(root),
            )
        ]


class FileAction(Action):
    """Read, write, append, replace, or list workspace files."""

    operation: Literal["read", "write", "append", "replace", "list"] = Field(
        description="File operation to perform."
    )
    path: str = Field(default=".", description="Workspace-relative file or directory.")
    content: str | None = Field(
        default=None,
        description="Content for write or append operations.",
    )
    old: str | None = Field(
        default=None,
        description="Text to replace for replace operations.",
    )
    new: str | None = Field(
        default=None,
        description="Replacement text for replace operations.",
    )
    start_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based first line for read operations.",
    )
    max_lines: int = Field(
        default=200,
        ge=1,
        le=2000,
        description="Maximum lines to return for read/list operations.",
    )


class FileObservation(Observation):
    """File operation result."""


class FileExecutor(ToolExecutor[FileAction, FileObservation]):
    """Perform simple file operations inside the workspace."""

    def __init__(self, working_dir: Path) -> None:
        self._working_dir = working_dir

    def __call__(
        self,
        action: FileAction,
        conversation=None,  # noqa: ARG002
    ) -> FileObservation:
        try:
            target = _resolve_workspace_path(self._working_dir, action.path)
            if action.operation == "read":
                return self._read(target, action)
            if action.operation == "write":
                return self._write(target, action.content or "")
            if action.operation == "append":
                return self._append(target, action.content or "")
            if action.operation == "replace":
                return self._replace(target, action.old, action.new)
            if action.operation == "list":
                return self._list(target, action.max_lines)
        except Exception as exc:  # noqa: BLE001 - tool errors go back to the LLM.
            return FileObservation.from_text(str(exc), is_error=True)
        return FileObservation.from_text(
            f"unknown operation: {action.operation}",
            is_error=True,
        )

    def _read(self, target: Path, action: FileAction) -> FileObservation:
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = max((action.start_line or 1) - 1, 0)
        end = start + action.max_lines
        selected = lines[start:end]
        numbered = "\n".join(
            f"{idx}: {line}" for idx, line in enumerate(selected, start=start + 1)
        )
        if end < len(lines):
            numbered += f"\n[showing {len(selected)} of {len(lines)} lines]"
        return FileObservation.from_text(_truncate(numbered))

    def _write(self, target: Path, content: str) -> FileObservation:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return FileObservation.from_text(f"wrote {target}")

    def _append(self, target: Path, content: str) -> FileObservation:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(content)
        return FileObservation.from_text(f"appended {len(content)} characters to {target}")

    def _replace(
        self,
        target: Path,
        old: str | None,
        new: str | None,
    ) -> FileObservation:
        if not old:
            return FileObservation.from_text(
                "replace operation requires a non-empty 'old' value",
                is_error=True,
            )
        text = target.read_text(encoding="utf-8", errors="replace")
        if old not in text:
            return FileObservation.from_text("'old' text was not found", is_error=True)
        target.write_text(text.replace(old, new or "", 1), encoding="utf-8")
        return FileObservation.from_text(f"replaced text in {target}")

    def _list(self, target: Path, max_lines: int) -> FileObservation:
        if target.is_file():
            return FileObservation.from_text(str(target))
        entries = sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name))
        lines = [
            f"{entry.name}/" if entry.is_dir() else entry.name for entry in entries[:max_lines]
        ]
        if len(entries) > max_lines:
            lines.append(f"[showing {max_lines} of {len(entries)} entries]")
        return FileObservation.from_text("\n".join(lines))


class FileTool(ToolDefinition[FileAction, FileObservation]):
    """OpenHands SDK tool for workspace file operations."""

    @classmethod
    def create(cls, conv_state, **params) -> Sequence[ToolDefinition]:
        root = _workspace_root(conv_state)
        return [
            cls(
                description=(
                    "Read, write, append, replace, or list files in the workspace. "
                    "Paths are confined to the workspace root. Prefer replace for "
                    "small targeted edits and shell for formatters/tests."
                ),
                action_type=FileAction,
                observation_type=FileObservation,
                executor=FileExecutor(root),
            )
        ]


def register_openhands_harness_tools() -> list[str]:
    """Register local OpenHands SDK tools and return their tool names."""
    global _REGISTERED
    with _REGISTER_LOCK:
        if not _REGISTERED:
            register_tool(ShellTool.name, ShellTool)
            register_tool(FileTool.name, FileTool)
            _REGISTERED = True
    return [ShellTool.name, FileTool.name]
