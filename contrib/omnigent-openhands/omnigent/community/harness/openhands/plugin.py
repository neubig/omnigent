"""Plugin contribution for the OpenHands SDK community harness."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omnigent.harness_capabilities import (
    AuthModel,
    EffortFamily,
    Elicitation,
    HarnessCapabilities,
    IntegrationMode,
    ModelFamily,
    Resume,
)
from omnigent.harness_plugins import HarnessContribution

OPENHANDS_HARNESS = "openhands"
OPENHANDS_ALIAS = "openhands-sdk"

OPENHANDS_MODEL_ENV = "HARNESS_OPENHANDS_MODEL"
OPENHANDS_API_KEY_ENV = "HARNESS_OPENHANDS_API_KEY"
OPENHANDS_BASE_URL_ENV = "HARNESS_OPENHANDS_BASE_URL"
OPENHANDS_CWD_ENV = "HARNESS_OPENHANDS_CWD"
OPENHANDS_ENABLE_BROWSER_ENV = "HARNESS_OPENHANDS_ENABLE_BROWSER"
OPENHANDS_ENABLE_SUB_AGENTS_ENV = "HARNESS_OPENHANDS_ENABLE_SUB_AGENTS"


def _string_config(config: object, key: str) -> str | None:
    if isinstance(config, dict):
        value = config.get(key)
        return str(value) if value not in (None, "") else None
    return None


def _bool_config(config: object, key: str) -> str | None:
    if not isinstance(config, dict) or key not in config:
        return None
    return "true" if bool(config[key]) else "false"


def build_openhands_spawn_env(
    spec: Any,
    *,
    cwd: Path | None = None,
    workdir: Path | None = None,
) -> dict[str, str]:
    """Build OpenHands harness env vars from an Omnigent agent spec."""
    del workdir
    env: dict[str, str] = {}

    model = getattr(spec, "model", None)
    executor = getattr(spec, "executor", None)
    if model is None and executor is not None:
        model = getattr(executor, "model", None)
    if model:
        env[OPENHANDS_MODEL_ENV] = str(model)

    config = getattr(executor, "config", None)
    if cwd is not None:
        env[OPENHANDS_CWD_ENV] = str(cwd)
    elif (configured_cwd := _string_config(config, "cwd")) is not None:
        env[OPENHANDS_CWD_ENV] = configured_cwd

    if (enable_browser := _bool_config(config, "enable_browser")) is not None:
        env[OPENHANDS_ENABLE_BROWSER_ENV] = enable_browser
    if (enable_sub_agents := _bool_config(config, "enable_sub_agents")) is not None:
        env[OPENHANDS_ENABLE_SUB_AGENTS_ENV] = enable_sub_agents

    auth = getattr(executor, "auth", None)
    api_key = getattr(auth, "api_key", None)
    if api_key:
        env[OPENHANDS_API_KEY_ENV] = str(api_key)
    base_url = getattr(auth, "base_url", None) or _string_config(config, "base_url")
    if base_url:
        env[OPENHANDS_BASE_URL_ENV] = str(base_url)

    return env


def get_contribution() -> HarnessContribution:
    """Return the OpenHands SDK harness contribution."""
    return HarnessContribution(
        name="omnigent-openhands",
        valid_harnesses=frozenset({OPENHANDS_HARNESS}),
        harness_modules={
            OPENHANDS_HARNESS: ("omnigent.community.harness.openhands.inner.openhands_harness"),
        },
        aliases={OPENHANDS_ALIAS: OPENHANDS_HARNESS},
        model_env_keys={OPENHANDS_HARNESS: OPENHANDS_MODEL_ENV},
        spawn_env_builders={
            OPENHANDS_HARNESS: (
                "omnigent.community.harness.openhands.plugin:build_openhands_spawn_env"
            ),
        },
        harness_labels={OPENHANDS_HARNESS: "OpenHands SDK"},
        capabilities={
            OPENHANDS_HARNESS: HarnessCapabilities(
                integration_mode=IntegrationMode.SDK_IN_PROCESS,
                elicitation=Elicitation.NONE,
                resume=Resume.COLD_ONLY,
                effort=EffortFamily.NONE,
                model_family=ModelFamily.MULTI,
                auth=AuthModel.OMNIGENT_CREDENTIAL,
                subagents=False,
                interrupt=True,
                streaming=True,
            )
        },
    )
