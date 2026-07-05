"""``harness: openhands`` wrap using the OpenHands Software Agent SDK."""

from __future__ import annotations

import os

from fastapi import FastAPI

from omnigent.community.harness.openhands.inner.openhands_executor import (
    OpenHandsSDKExecutor,
)
from omnigent.inner.executor import Executor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

_ENV_MODEL = "HARNESS_OPENHANDS_MODEL"
_ENV_API_KEY = "HARNESS_OPENHANDS_API_KEY"
_ENV_BASE_URL = "HARNESS_OPENHANDS_BASE_URL"
_ENV_CWD = "HARNESS_OPENHANDS_CWD"
_ENV_ENABLE_BROWSER = "HARNESS_OPENHANDS_ENABLE_BROWSER"
_ENV_ENABLE_SUB_AGENTS = "HARNESS_OPENHANDS_ENABLE_SUB_AGENTS"


def _truthy(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _build_openhands_executor() -> Executor:
    return OpenHandsSDKExecutor(
        cwd=os.environ.get(_ENV_CWD) or None,
        model=os.environ.get(_ENV_MODEL) or None,
        api_key=os.environ.get(_ENV_API_KEY) or None,
        base_url=os.environ.get(_ENV_BASE_URL) or None,
        enable_browser=_truthy(_ENV_ENABLE_BROWSER, default=False),
        enable_sub_agents=_truthy(_ENV_ENABLE_SUB_AGENTS, default=False),
    )


def create_app() -> FastAPI:
    """Build the OpenHands harness FastAPI app."""
    adapter = ExecutorAdapter(
        executor_factory=_build_openhands_executor,
        harness_label="OpenHands",
    )
    return adapter.build()
