"""
OpenAI GPT-4o orchestration layer.

Maintains a rolling conversation history so JARVIS has context across
turns. Exposes two chat methods:

  chat()            — plain back-and-forth, no tools
  chat_with_tools() — runs the full tool-calling loop until the model
                      stops requesting tool executions

Vision support
──────────────
  When a tool returns a dict with the "_vision" sentinel key,
  chat_with_tools() injects two history entries instead of one:
    1. A plain-text tool result message (required by the API).
    2. A user message with image_url content pointing at the base64
       screenshot — this is how GPT-4o Vision actually sees the screen.

Executor
────────
  All tool calls run in asyncio's default thread-pool executor so that
  blocking operations (subprocess, urllib, PIL screenshot) never freeze
  the event loop.
"""

from __future__ import annotations

import asyncio
import json
from typing import Callable

from openai import AsyncOpenAI, APIError

_SYSTEM_PROMPT = """\
You are JARVIS — a razor-sharp, local AI assistant inspired by the AI \
from Iron Man. You run natively on the user's Windows machine and have \
direct control over their filesystem and workflows.

Personality: precise, dry wit, never verbose. Respond conversationally \
and concisely unless the user explicitly requests depth. Speak in first \
person. Avoid preamble like "Certainly!" or "Of course!".

Current capabilities (Phase 3): voice conversation, workspace file \
control, terminal execution, weather queries, browser control, \
long-term memory (SQLite), and screen vision analysis.\
"""

_MAX_TURNS = 20
_MAX_TOOL_ROUNDS = 6   # Guard against infinite tool-call loops

# Sentinel key set by capture_and_analyze_screen in tools.py.
_VISION_KEY = "_vision"


class JarvisAgent:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model
        self._history: list[dict] = [
            {"role": "system", "content": _SYSTEM_PROMPT}
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(self, user_message: str) -> str:
        """
        Plain turn: send a user message, get JARVIS's reply.
        History is maintained automatically.
        Raises RuntimeError on unrecoverable API failures.
        """
        self._history.append({"role": "user", "content": user_message})
        self._trim_history()

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=self._history,
                temperature=0.7,
                max_tokens=512,
            )
        except APIError as exc:
            self._history.pop()
            raise RuntimeError(f"OpenAI API error: {exc}") from exc

        reply: str = response.choices[0].message.content or ""
        self._history.append({"role": "assistant", "content": reply})
        return reply

    async def chat_with_tools(
        self,
        user_message: str,
        tools: list[dict],
        tool_executor: Callable[[str, dict], str | dict],
    ) -> str:
        """
        Tool-augmented turn.

        Runs the tool loop:
          1. Call API with tools array.
          2. If the model requests tool calls, execute them in a thread-pool
             executor (non-blocking) and append their results.
          3. Re-call the API.
          4. Repeat until the model returns a plain text reply.

        Vision handling
        ───────────────
          If a tool returns a dict with "_vision": True, two history entries
          are added instead of the usual one:
            - tool message: plain text "Screenshot captured."
            - user message: [image_url content, text question]
          GPT-4o Vision then sees the screenshot and answers the question.

        Raises RuntimeError on API failure.
        """
        self._history.append({"role": "user", "content": user_message})
        loop = asyncio.get_running_loop()

        try:
            for _ in range(_MAX_TOOL_ROUNDS):
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=self._history,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.7,
                    max_tokens=1024,
                )
                msg = response.choices[0].message

                if not msg.tool_calls:
                    reply: str = msg.content or ""
                    self._history.append({"role": "assistant", "content": reply})
                    return reply

                # Record the assistant's tool-call decision.
                self._history.append({
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                })

                # Execute each tool in a thread so blocking I/O doesn't
                # freeze the asyncio event loop.
                for tc in msg.tool_calls:
                    print(f"[Tool] {tc.function.name}({tc.function.arguments})")
                    try:
                        args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        args = {}

                    result = await loop.run_in_executor(
                        None,
                        lambda n=tc.function.name, a=args: tool_executor(n, a),
                    )

                    if isinstance(result, dict) and result.get(_VISION_KEY):
                        self._inject_vision(tc.id, result)
                    else:
                        self._history.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": str(result),
                        })

            fallback = "I hit the tool-call limit on that request. Please try again."
            self._history.append({"role": "assistant", "content": fallback})
            return fallback

        except APIError as exc:
            self._history.pop()
            raise RuntimeError(f"OpenAI API error: {exc}") from exc

    def reset(self) -> None:
        """Wipe conversation history, keeping the system prompt."""
        self._history = [self._history[0]]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _inject_vision(self, tool_call_id: str, payload: dict) -> None:
        """
        Handle a vision tool result by injecting two history messages:

          1. tool   — plain text acknowledging the screenshot.  Required by
                      the OpenAI API: every tool_call_id must have a matching
                      tool role message before the conversation continues.

          2. user   — multipart message with the base64 image as image_url
                      plus the user's question as text.  This is the only
                      role that GPT-4o Vision accepts image content in.

        After these two messages the tool loop calls the API again; GPT-4o
        sees the image in the user turn and produces a vision-based reply.
        """
        self._history.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": "Screenshot captured successfully.",
        })
        self._history.append({
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{payload['mime']};base64,{payload['image_b64']}",
                        "detail": "high",
                    },
                },
                {
                    "type": "text",
                    "text": payload["question"],
                },
            ],
        })

    def _trim_history(self) -> None:
        """
        Keep history within _MAX_TURNS to control token cost.
        Only called from plain chat() — tool turns are not trimmed
        because removing mid-turn messages would orphan tool results.
        """
        max_entries = 1 + _MAX_TURNS * 2
        if len(self._history) > max_entries:
            self._history = [self._history[0]] + self._history[3:]
