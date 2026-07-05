"""Tests for the OpenHands community harness contribution."""

from __future__ import annotations

from types import SimpleNamespace

from omnigent.community.harness.openhands.plugin import (
    OPENHANDS_API_KEY_ENV,
    OPENHANDS_BASE_URL_ENV,
    OPENHANDS_CWD_ENV,
    OPENHANDS_ENABLE_BROWSER_ENV,
    OPENHANDS_HARNESS,
    OPENHANDS_MODEL_ENV,
    build_openhands_spawn_env,
    get_contribution,
)


def test_contribution_registers_openhands_harness() -> None:
    contribution = get_contribution()

    assert contribution.name == "omnigent-openhands"
    assert contribution.valid_harnesses == frozenset({OPENHANDS_HARNESS})
    assert contribution.aliases == {"openhands-sdk": OPENHANDS_HARNESS}
    assert contribution.harness_modules == {
        OPENHANDS_HARNESS: "omnigent.community.harness.openhands.inner.openhands_harness"
    }
    assert contribution.model_env_keys == {OPENHANDS_HARNESS: OPENHANDS_MODEL_ENV}
    assert contribution.spawn_env_builders == {
        OPENHANDS_HARNESS: (
            "omnigent.community.harness.openhands.plugin:build_openhands_spawn_env"
        )
    }
    assert contribution.harness_labels == {OPENHANDS_HARNESS: "OpenHands SDK"}
    assert OPENHANDS_HARNESS in contribution.capabilities


def test_build_openhands_spawn_env_from_spec() -> None:
    auth = SimpleNamespace(api_key="sk-test", base_url="https://gateway.example/v1")
    spec = SimpleNamespace(
        model="openai/gpt-5.5",
        executor=SimpleNamespace(
            model=None,
            auth=auth,
            config={"enable_browser": True},
        ),
    )

    env = build_openhands_spawn_env(spec, cwd=None)

    assert env[OPENHANDS_MODEL_ENV] == "openai/gpt-5.5"
    assert env[OPENHANDS_API_KEY_ENV] == "sk-test"
    assert env[OPENHANDS_BASE_URL_ENV] == "https://gateway.example/v1"
    assert env[OPENHANDS_ENABLE_BROWSER_ENV] == "true"


def test_build_openhands_spawn_env_prefers_runtime_cwd(tmp_path) -> None:
    spec = SimpleNamespace(
        model=None,
        executor=SimpleNamespace(
            model="openai/gpt-5-mini",
            auth=None,
            config={"cwd": "/ignored"},
        ),
    )

    env = build_openhands_spawn_env(spec, cwd=tmp_path)

    assert env[OPENHANDS_MODEL_ENV] == "openai/gpt-5-mini"
    assert env[OPENHANDS_CWD_ENV] == str(tmp_path)
