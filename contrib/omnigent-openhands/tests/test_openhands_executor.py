"""Tests for the OpenHands SDK executor adapter."""

from __future__ import annotations

from typing import Any

from omnigent.community.harness.openhands.inner.openhands_executor import (
    OpenHandsSDKExecutor,
    _content_text,
    _conversation_id,
    _finish_text,
    _history_prompt,
    _latest_user_text,
    _strip_think_blocks,
    _token_text,
)
from omnigent.inner.executor import TextChunk, TurnComplete


def test_latest_user_text_handles_omnigent_blocks() -> None:
    messages = [
        {"role": "user", "content": [{"type": "input_text", "text": "first"}]},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": [{"type": "input_text", "text": "second"}]},
    ]

    assert _latest_user_text(messages) == "second"


def test_history_prompt_includes_prior_turns_and_system_prompt() -> None:
    prompt = _history_prompt(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "follow-up"},
        ],
        "Use short answers.",
    )

    assert "Use short answers." in prompt
    assert "user: first" in prompt
    assert "assistant: answer" in prompt
    assert prompt.endswith("follow-up")


def test_token_text_reads_litellm_delta_shape() -> None:
    chunk = {"choices": [{"delta": {"content": "hello"}}]}

    assert _token_text(chunk) == "hello"


def test_token_text_suppresses_reasoning_delta() -> None:
    chunk = {"choices": [{"delta": {"reasoning_content": "hidden"}}]}

    assert _token_text(chunk) == ""


def test_content_text_reads_sdk_text_content_shape() -> None:
    block = type("Block", (), {"text": "hello"})()

    assert _content_text([block]) == "hello"


def test_strip_think_blocks_tracks_streaming_state() -> None:
    text, in_think = _strip_think_blocks("visible<think>hidden", False)
    assert text == "visible"
    assert in_think is True

    text, in_think = _strip_think_blocks("still hidden</think>done", in_think)
    assert text == "done"
    assert in_think is False


def test_finish_text_falls_back_to_action_message() -> None:
    assert _finish_text("finish", "", {"message": "DONE"}) == "DONE"
    assert _finish_text("finish", "OK", {"message": "DONE"}) == "OK"
    assert _finish_text("file_editor", "", {"message": "DONE"}) is None


def test_conversation_id_maps_session_key_to_uuid() -> None:
    generated = _conversation_id("session-1")

    assert generated == _conversation_id("session-1")
    assert _conversation_id(generated) == generated


async def test_run_turn_streams_mock_openhands_session(monkeypatch, tmp_path) -> None:
    class FakeConversation:
        def __init__(self) -> None:
            self._on_event = None
            self._on_token = None
            self.messages: list[str] = []
            self.interrupted = False

        def send_message(self, message: str) -> None:
            self.messages.append(message)

        async def arun(self) -> None:
            assert self._on_token is not None
            assert self._on_event is not None
            self._on_token({"choices": [{"delta": {"content": "hi"}}]})

        def interrupt(self) -> None:
            self.interrupted = True

        def close(self) -> None:
            pass

    fake = FakeConversation()
    executor = OpenHandsSDKExecutor(cwd=str(tmp_path), model="test-model")

    def fake_create_session(**kwargs: Any):
        assert kwargs["model"] == "test-model"
        return type(
            "State",
            (),
            {"conversation": fake, "model": "test-model", "streamed_text": False},
        )()

    monkeypatch.setattr(executor, "_create_session", fake_create_session)

    def fake_install_callbacks(state, queue):
        state.conversation._on_token = lambda chunk: queue.put_nowait(
            TextChunk(text=_token_text(chunk))
        )
        state.conversation._on_event = lambda _event: None

    monkeypatch.setattr(executor, "_install_callbacks", fake_install_callbacks)

    events = [
        event
        async for event in executor.run_turn(
            messages=[{"role": "user", "content": "hello", "session_id": "s1"}],
            tools=[],
            system_prompt="",
        )
    ]

    assert fake.messages == ["hello"]
    assert any(isinstance(event, TextChunk) and event.text == "hi" for event in events)
    assert isinstance(events[-1], TurnComplete)


async def test_interrupt_session_calls_conversation_interrupt(tmp_path) -> None:
    class FakeConversation:
        def __init__(self) -> None:
            self.interrupted = False

        def interrupt(self) -> None:
            self.interrupted = True

    executor = OpenHandsSDKExecutor(cwd=str(tmp_path), model="test-model")
    fake = FakeConversation()
    executor._sessions["s1"] = type(
        "State", (), {"conversation": fake, "model": "test-model", "streamed_text": False}
    )()

    assert await executor.interrupt_session("s1") is True
    assert fake.interrupted is True
    assert await executor.interrupt_session("missing") is False
