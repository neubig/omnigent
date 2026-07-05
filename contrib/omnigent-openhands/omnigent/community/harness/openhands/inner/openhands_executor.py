"""OpenHands SDK executor for Omnigent community harnesses."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from omnigent.inner.executor import (
    Executor,
    ExecutorConfig,
    ExecutorError,
    ExecutorEvent,
    Message,
    TextChunk,
    ToolCallComplete,
    ToolCallRequest,
    ToolCallStatus,
    ToolSpec,
    TurnComplete,
)

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gpt-5.5"
_DONE = object()
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


@dataclass
class _OpenHandsSession:
    conversation: Any
    model: str
    streamed_text: bool = False


def _session_key(messages: list[Message]) -> str:
    for msg in reversed(messages):
        if msg.get("session_id"):
            return str(msg["session_id"])
    return "default"


def _conversation_id(session_key: str) -> str:
    try:
        return str(uuid.UUID(session_key))
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"omnigent-openhands:{session_key}"))


def _message_text(message: Message) -> str:
    content = message.get("content")
    return _content_text(content)


def _content_text(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
        elif isinstance(getattr(block, "text", None), str):
            parts.append(block.text)
    return "\n".join(part for part in parts if part)


def _latest_user_text(messages: list[Message]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return _message_text(message)
    return ""


def _history_prompt(messages: list[Message], system_prompt: str) -> str:
    lines: list[str] = []
    if system_prompt.strip():
        lines.append(system_prompt.strip())
        lines.append("")

    latest_user_index = max(
        (idx for idx, msg in enumerate(messages) if msg.get("role") == "user"),
        default=-1,
    )
    if latest_user_index <= 0:
        return "\n".join([*lines, _latest_user_text(messages)]).strip()

    lines.append("Conversation so far:")
    for message in messages[:latest_user_index]:
        role = str(message.get("role", "message"))
        text = _message_text(message).strip()
        if text:
            lines.append(f"{role}: {text}")

    latest = _message_text(messages[latest_user_index]).strip()
    lines.append("")
    lines.append("Current user message:")
    lines.append(latest)
    return "\n".join(lines).strip()


def _tool_args_from_action(event: Any) -> dict[str, Any]:
    action = getattr(event, "action", None)
    if action is not None and hasattr(action, "model_dump"):
        return action.model_dump(exclude_none=True)
    tool_call = getattr(event, "tool_call", None)
    raw_args = getattr(tool_call, "arguments", None)
    if isinstance(raw_args, str) and raw_args:
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return {"arguments": raw_args}
        return parsed if isinstance(parsed, dict) else {"arguments": parsed}
    return {}


def _tool_result_from_observation(event: Any) -> Any:
    observation = getattr(event, "observation", None)
    if observation is None:
        return None
    if hasattr(observation, "to_llm_content"):
        return _content_text(observation.to_llm_content)
    if hasattr(observation, "model_dump"):
        return observation.model_dump(exclude_none=True)
    return str(observation)


def _token_text(chunk: Any) -> str:
    if isinstance(chunk, dict):
        choices = chunk.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            return content if isinstance(content, str) else ""
        delta = chunk.get("delta")
        return delta if isinstance(delta, str) else ""

    choices = getattr(chunk, "choices", None) or []
    if choices:
        first = choices[0]
        delta = getattr(first, "delta", None)
        content = getattr(delta, "content", None)
        return content if isinstance(content, str) else ""
    delta = getattr(chunk, "delta", None)
    return delta if isinstance(delta, str) else ""


def _strip_think_blocks(text: str, in_think: bool) -> tuple[str, bool]:
    visible: list[str] = []
    index = 0
    while index < len(text):
        if in_think:
            close_index = text.find(_THINK_CLOSE, index)
            if close_index == -1:
                return "".join(visible), True
            index = close_index + len(_THINK_CLOSE)
            in_think = False
            continue

        open_index = text.find(_THINK_OPEN, index)
        if open_index == -1:
            visible.append(text[index:])
            break
        visible.append(text[index:open_index])
        index = open_index + len(_THINK_OPEN)
        in_think = True
    return "".join(visible), in_think


def _finish_text(tool_name: str, result: Any, args: dict[str, Any]) -> str | None:
    if tool_name != "finish":
        return None
    if isinstance(result, str) and result:
        return result
    message = args.get("message")
    return message if isinstance(message, str) and message else None


class OpenHandsSDKExecutor(Executor):
    """Run Omnigent turns through the OpenHands Software Agent SDK."""

    def __init__(
        self,
        *,
        cwd: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        enable_browser: bool = True,
        enable_sub_agents: bool = False,
        max_iterations: int = 500,
        stream: bool = True,
    ) -> None:
        self._cwd = cwd
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._enable_browser = enable_browser
        self._enable_sub_agents = enable_sub_agents
        self._max_iterations = max_iterations
        self._stream = stream
        self._sessions: dict[str, _OpenHandsSession] = {}

    def supports_streaming(self) -> bool:
        return True

    def supports_tool_calling(self) -> bool:
        return True

    def handles_tools_internally(self) -> bool:
        return True

    def supports_live_message_queue(self) -> bool:
        return False

    async def interrupt_session(self, session_key: str) -> bool:
        state = self._sessions.get(session_key)
        if state is None:
            return False
        state.conversation.interrupt()
        return True

    async def close_session(self, session_key: str) -> None:
        state = self._sessions.pop(session_key, None)
        if state is not None:
            state.conversation.close()

    async def close(self) -> None:
        for session_key in list(self._sessions):
            await self.close_session(session_key)

    async def run_turn(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str,
        config: ExecutorConfig | None = None,
    ) -> AsyncIterator[ExecutorEvent]:
        del tools
        cfg = config or ExecutorConfig()
        session_key = _session_key(messages)
        model = cfg.model or self._model or _DEFAULT_MODEL
        cwd = self._cwd or os.getcwd()

        state = self._sessions.get(session_key)
        if state is None or state.model != model:
            try:
                state = self._sessions[session_key] = self._create_session(
                    session_key=session_key,
                    model=model,
                    cwd=cwd,
                    queue=None,
                )
            except Exception as exc:  # noqa: BLE001 - converted at executor boundary.
                yield ExecutorError(
                    message=f"Failed to initialize OpenHands SDK session: {exc}",
                    retryable=False,
                )
                return

        queue: asyncio.Queue[ExecutorEvent | object] = asyncio.Queue()
        state.streamed_text = False
        self._install_callbacks(state, queue)

        prompt = (
            _latest_user_text(messages)
            if len([m for m in messages if m.get("role") == "user"]) <= 1
            else _history_prompt(messages, system_prompt)
        )
        if not prompt:
            yield ExecutorError(message="OpenHands harness received no user message")
            return

        state.conversation.send_message(prompt)

        async def _run() -> None:
            try:
                arun = getattr(state.conversation, "arun", None)
                if arun is not None:
                    result = arun()
                    if inspect.isawaitable(result):
                        await result
                    return
                await asyncio.to_thread(state.conversation.run)
            except Exception as exc:  # noqa: BLE001 - surfaced as ExecutorError.
                await queue.put(
                    ExecutorError(message=f"OpenHands SDK error: {exc}", retryable=False)
                )
            finally:
                await queue.put(_DONE)

        task = asyncio.create_task(_run(), name=f"openhands-sdk-run:{session_key}")
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                if isinstance(item, ExecutorEvent):
                    yield item
            await task
            yield TurnComplete(response=None)
        except asyncio.CancelledError:
            state.conversation.interrupt()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            raise

    def _create_session(
        self,
        *,
        session_key: str,
        model: str,
        cwd: str,
        queue: asyncio.Queue[ExecutorEvent | object] | None,
    ) -> _OpenHandsSession:
        del queue
        from openhands.sdk import LLM, Agent, Conversation, Tool
        from openhands.tools.preset.default import get_default_tools

        llm_kwargs: dict[str, Any] = {
            "model": model,
            "base_url": self._base_url,
            "stream": self._stream,
            "usage_id": f"omnigent-openhands-{session_key}",
        }
        if self._api_key:
            llm_kwargs["api_key"] = SecretStr(self._api_key)
        llm = LLM(**llm_kwargs)
        sdk_tools = get_default_tools(
            enable_browser=self._enable_browser,
            enable_sub_agents=self._enable_sub_agents,
        )
        agent = Agent(llm=llm, tools=[Tool(name=tool.name) for tool in sdk_tools])
        workspace = Path(cwd)
        workspace.mkdir(parents=True, exist_ok=True)
        conversation = Conversation(
            agent=agent,
            workspace=workspace,
            conversation_id=_conversation_id(session_key),
            max_iteration_per_run=self._max_iterations,
            callbacks=[],
            token_callbacks=[],
            visualizer=None,
        )
        return _OpenHandsSession(conversation=conversation, model=model)

    def _install_callbacks(
        self,
        state: _OpenHandsSession,
        queue: asyncio.Queue[ExecutorEvent | object],
    ) -> None:
        from openhands.sdk.event import ActionEvent, MessageEvent, ObservationEvent
        from openhands.sdk.llm import content_to_str

        loop = asyncio.get_running_loop()
        pending_tools: dict[str, tuple[str, float, dict[str, Any]]] = {}
        in_think_block = False

        def put(event: ExecutorEvent) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def on_token(chunk: Any) -> None:
            nonlocal in_think_block
            text = _token_text(chunk)
            text, in_think_block = _strip_think_blocks(text, in_think_block)
            if text.strip():
                state.streamed_text = True
                put(TextChunk(text=text))

        def on_event(event: Any) -> None:
            if isinstance(event, ActionEvent):
                call_id = str(getattr(event, "tool_call_id", "") or "")
                tool_name = str(getattr(event, "tool_name", "") or "tool")
                args = _tool_args_from_action(event)
                pending_tools[call_id] = (tool_name, time.monotonic(), args)
                put(
                    ToolCallRequest(
                        name=tool_name,
                        args=args,
                        metadata={"call_id": call_id},
                    )
                )
                finish_text = _finish_text(tool_name, None, args)
                if finish_text and not state.streamed_text:
                    state.streamed_text = True
                    put(TextChunk(text=finish_text))
            elif isinstance(event, ObservationEvent):
                call_id = str(getattr(event, "tool_call_id", "") or "")
                tool_name, started, args = pending_tools.pop(
                    call_id,
                    (
                        str(getattr(event, "tool_name", "") or "tool"),
                        time.monotonic(),
                        {},
                    ),
                )
                result = _tool_result_from_observation(event)
                put(
                    ToolCallComplete(
                        name=tool_name,
                        status=ToolCallStatus.SUCCESS,
                        result=result,
                        duration_ms=(time.monotonic() - started) * 1000,
                        metadata={"call_id": call_id},
                    )
                )
                finish_text = _finish_text(tool_name, result, args)
                if tool_name == "finish" and finish_text and not state.streamed_text:
                    state.streamed_text = True
                    put(TextChunk(text=finish_text))
            elif isinstance(event, MessageEvent) and event.source == "agent":
                if state.streamed_text:
                    return
                text = "".join(content_to_str(event.llm_message.content))
                if text:
                    put(TextChunk(text=text))

        state.conversation._on_token = on_token
        base_callback = getattr(state.conversation, "_base_callback", None)
        callbacks = [on_event]
        if base_callback is not None:
            callbacks.append(base_callback)
        on_event_callback = state.conversation.compose_callbacks(callbacks)
        tree_stamping = getattr(state.conversation, "_tree_stamping", None)
        if tree_stamping is not None:
            on_event_callback = tree_stamping(on_event_callback)
        state.conversation._on_event = on_event_callback
