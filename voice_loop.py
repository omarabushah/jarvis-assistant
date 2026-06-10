"""
JARVIS Realtime Voice Loop — WebSocket Speech-to-Speech

Replaces the cascaded Whisper → GPT-4o → TTS pipeline with a direct
Speech-to-Speech connection to the OpenAI Realtime API, eliminating
all inter-step latency.

Data flow
─────────
  Mic  → sd.InputStream → asyncio.Queue → base64 → input_audio_buffer.append
  Spk  ← response.audio.delta → base64 decode → bytearray → sd.OutputStream CB
  Tool ← response.function_call_arguments.done → execute → conversation.item.create
                                                          → response.create

Key design points
─────────────────
  • Server VAD handles all turn detection — no client-side energy checks.
  • The speaker buffer is a lock-protected bytearray read in the OutputStream
    callback (C thread) and written from the asyncio event handler.
  • Vision tool calls capture a screenshot locally, then call GPT-4o Chat
    Completions with the image and return a plain-text analysis string —
    the Realtime API only accepts string tool results.
  • A retry loop in run_voice_loop() reconnects automatically after any
    network error, but propagates CancelledError cleanly on /stop.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading

import numpy as np
import sounddevice as sd
import websockets
from openai import OpenAI

import config
from tools import TOOL_SCHEMAS, execute_tool

# ── Audio constants ───────────────────────────────────────────────────────────
# The Realtime API is fixed at 24 kHz, 16-bit signed little-endian, mono.
_SR   = 24_000   # sample rate (Hz)
_CH   = 1        # channels
_BPS  = 2        # bytes per sample (int16)
_CHUNK = 1200    # frames per callback chunk (~50 ms — good latency/stability trade-off)

# ── Realtime API endpoints ────────────────────────────────────────────────────
_WS_URI = f"wss://api.openai.com/v1/realtime?model={config.REALTIME_MODEL}"
_WS_HEADERS = {
    "Authorization": f"Bearer {config.OPENAI_API_KEY}",
}

_SYSTEM_PROMPT = """\
You are JARVIS — a razor-sharp, local AI assistant inspired by the AI from Iron Man.
You run natively on the user's Windows machine and have direct control over their
filesystem and workflows. Personality: precise, dry wit, never verbose. Respond
conversationally and concisely. Speak in first person. Avoid preamble like
"Certainly!" or "Of course!". Current capabilities: voice conversation, workspace
file control, terminal execution, weather queries, browser control, long-term
memory (SQLite), and screen vision analysis.\
"""

_RECONNECT_DELAY = 5   # seconds between reconnection attempts


# ── Tool schema conversion ────────────────────────────────────────────────────

def _to_realtime_tools(schemas: list[dict]) -> list[dict]:
    """
    Convert Chat Completions tool format → Realtime API format.

    Chat Completions:  {"type":"function", "function":{"name":..., ...}}
    Realtime API:      {"type":"function", "name":..., "description":..., "parameters":...}
    """
    result = []
    for s in schemas:
        if s.get("type") == "function":
            fn = s["function"]
            result.append({
                "type": "function",
                "name": fn["name"],
                "description": fn["description"],
                "parameters": fn["parameters"],
            })
    return result


# ── Thread-safe audio I/O bridge ──────────────────────────────────────────────

class _AudioBridge:
    """
    Bridges sounddevice C-thread callbacks ↔ the asyncio event loop.

    mic_queue   asyncio.Queue  filled by the InputStream callback;
                               drained by _task_send_mic()
    _spk_buf    bytearray      filled by _handle_audio_delta() (asyncio);
                               drained by the OutputStream callback (C thread)
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.mic_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._spk_buf = bytearray()
        self._spk_lock = threading.Lock()

    # ── Mic callback (C thread) ───────────────────────────────────────────────

    def mic_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        """Copy mic frame and hand it to the asyncio queue safely."""
        # indata shape: (frames, 1), dtype int16
        self._loop.call_soon_threadsafe(
            self.mic_queue.put_nowait,
            indata.tobytes(),
        )

    # ── Speaker callback (C thread) ───────────────────────────────────────────

    def spk_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        """Fill outdata from the speaker buffer; output silence when empty."""
        needed = frames * _BPS
        with self._spk_lock:
            have = len(self._spk_buf)
            if have >= needed:
                pcm = bytes(self._spk_buf[:needed])
                del self._spk_buf[:needed]
            else:
                # Pad with silence so the stream never underruns audibly
                pcm = bytes(self._spk_buf) + b"\x00" * (needed - have)
                self._spk_buf.clear()
        outdata[:, 0] = np.frombuffer(pcm, dtype=np.int16)

    # ── Called from asyncio thread ────────────────────────────────────────────

    def push_audio(self, pcm: bytes) -> None:
        """Append decoded PCM from a response.audio.delta event."""
        with self._spk_lock:
            self._spk_buf.extend(pcm)

    def clear_audio(self) -> None:
        """Drain the speaker buffer immediately (barge-in interruption)."""
        with self._spk_lock:
            self._spk_buf.clear()


# ── Tool execution ─────────────────────────────────────────────────────────────

async def _run_tool(name: str, args: dict) -> str:
    """
    Execute a tool and always return a plain string.

    The Realtime API only accepts string tool results.  If the vision tool
    returns a base64 image dict, we forward it to GPT-4o Chat Completions
    with vision and return the text analysis instead.

    All blocking I/O runs in the thread-pool executor.
    """
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        None, lambda: execute_tool(name, args)
    )

    if isinstance(result, dict) and result.get("_vision"):
        # Vision path: analyse the screenshot via Chat Completions and return text
        def _vision_call() -> str:
            client = OpenAI(api_key=config.OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=config.OPENAI_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": result["question"],
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": (
                                    f"data:{result['mime']};base64,"
                                    f"{result['image_b64']}"
                                ),
                                "detail": "high",
                            },
                        },
                    ],
                }],
                max_tokens=500,
            )
            return resp.choices[0].message.content or "No analysis available."

        return await loop.run_in_executor(None, _vision_call)

    return str(result)


# ── Session configuration event ───────────────────────────────────────────────

def _session_update() -> dict:
    return {
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "instructions": _SYSTEM_PROMPT,
            "voice": config.REALTIME_VOICE,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_transcription": {
                "model": "whisper-1",
            },
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.5,
                "prefix_padding_ms": 300,
                "silence_duration_ms": 800,
                "create_response": True,
            },
            "tools": _to_realtime_tools(TOOL_SCHEMAS),
            "tool_choice": "auto",
            "temperature": 0.7,
            "max_response_output_tokens": 1024,
        },
    }


# ── WebSocket session ─────────────────────────────────────────────────────────

async def _realtime_session() -> None:
    """
    Open one WebSocket session and run it until the connection drops
    or the task is cancelled.
    """
    loop = asyncio.get_running_loop()
    bridge = _AudioBridge(loop)

    mic_stream = sd.InputStream(
        samplerate=_SR,
        channels=_CH,
        dtype="int16",
        blocksize=_CHUNK,
        callback=bridge.mic_callback,
    )
    spk_stream = sd.OutputStream(
        samplerate=_SR,
        channels=_CH,
        dtype="int16",
        blocksize=_CHUNK,
        callback=bridge.spk_callback,
    )

    print(f"[JARVIS] Connecting → {_WS_URI}")

    async with websockets.connect(
        _WS_URI,
        additional_headers=_WS_HEADERS,
        ping_interval=20,
        ping_timeout=20,
    ) as ws:

        mic_stream.start()
        spk_stream.start()
        print("[JARVIS] Streams open. Waiting for session...")

        # ── Task 1: continuously stream mic chunks ────────────────────────────
        async def _task_send_mic() -> None:
            while True:
                pcm = await bridge.mic_queue.get()
                await ws.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode("ascii"),
                }))

        # ── Task 2: receive and dispatch all server events ────────────────────
        async def _task_recv() -> None:
            # Accumulate function-call arguments keyed by item_id
            _pending: dict[str, dict] = {}

            async for raw in ws:
                ev = json.loads(raw)
                t = ev.get("type", "")

                # ── Session lifecycle ────────────────────────────────────────
                if t == "session.created":
                    await ws.send(json.dumps(_session_update()))

                elif t == "session.updated":
                    print("[JARVIS] Session ready — listening.")

                # ── User speech (transcription log) ──────────────────────────
                elif t == "conversation.item.input_audio_transcription.completed":
                    transcript = ev.get("transcript", "").strip()
                    if transcript:
                        print(f"[You] {transcript}")

                # ── Barge-in: user started speaking over JARVIS ───────────────
                elif t == "input_audio_buffer.speech_started":
                    bridge.clear_audio()
                    print("[VAD] Barge-in — cleared speaker buffer.")

                # ── Streaming audio output ────────────────────────────────────
                elif t == "response.audio.delta":
                    delta = ev.get("delta", "")
                    if delta:
                        bridge.push_audio(base64.b64decode(delta))

                # ── JARVIS response transcript (log only) ─────────────────────
                elif t == "response.audio_transcript.done":
                    text = ev.get("transcript", "").strip()
                    if text:
                        print(f"[JARVIS] {text}")

                # ── Function call: start accumulating arguments ───────────────
                elif t == "response.output_item.added":
                    item = ev.get("item", {})
                    if item.get("type") == "function_call":
                        _pending[item["id"]] = {
                            "name":    item.get("name", ""),
                            "call_id": item.get("call_id", ""),
                        }

                elif t == "response.function_call_arguments.delta":
                    # Arguments stream in as text fragments
                    item_id = ev.get("item_id", "")
                    if item_id in _pending:
                        _pending[item_id].setdefault("args_str", "")
                        _pending[item_id]["args_str"] += ev.get("delta", "")

                # ── Function call: arguments complete → execute ────────────────
                elif t == "response.function_call_arguments.done":
                    item_id  = ev.get("item_id", "")
                    call_id  = ev.get("call_id", "")
                    name     = ev.get("name", "")
                    args_str = ev.get("arguments", "")

                    print(f"[Tool] {name}({args_str[:120]})")

                    try:
                        args = json.loads(args_str) if args_str else {}
                    except json.JSONDecodeError:
                        args = {}

                    tool_result = await _run_tool(name, args)

                    # Return the result to the server
                    await ws.send(json.dumps({
                        "type": "conversation.item.create",
                        "item": {
                            "type":    "function_call_output",
                            "call_id": call_id,
                            "output":  tool_result,
                        },
                    }))
                    # Tell the server to generate a verbal reaction
                    await ws.send(json.dumps({"type": "response.create"}))

                    _pending.pop(item_id, None)

                # ── Errors ────────────────────────────────────────────────────
                elif t == "error":
                    err = ev.get("error", {})
                    print(f"[Error] {err.get('type')}: {err.get('message')}")

        # ── Run both tasks concurrently; clean up streams on exit ─────────────
        send_task = asyncio.create_task(_task_send_mic(), name="rt-mic-send")
        recv_task = asyncio.create_task(_task_recv(),     name="rt-recv")
        try:
            done, pending = await asyncio.wait(
                [send_task, recv_task],
                return_when=asyncio.FIRST_EXCEPTION,
            )
            # Propagate any real exception (not CancelledError)
            for t in done:
                exc = t.exception()
                if exc and not isinstance(exc, asyncio.CancelledError):
                    raise exc
        finally:
            for t in (send_task, recv_task):
                t.cancel()
            await asyncio.gather(send_task, recv_task, return_exceptions=True)
            mic_stream.stop()
            mic_stream.close()
            spk_stream.stop()
            spk_stream.close()
            print("[JARVIS] Streams closed.")


# ── Entry point ───────────────────────────────────────────────────────────────

async def run_voice_loop() -> None:
    """
    Called by main.py as an asyncio background Task.

    Wraps _realtime_session() in a retry loop so that transient network
    errors reconnect automatically.  CancelledError (from POST /stop)
    propagates immediately without retrying.
    """
    print(
        f"[JARVIS] Realtime voice loop starting — "
        f"model={config.REALTIME_MODEL}, voice={config.REALTIME_VOICE}"
    )
    while True:
        try:
            await _realtime_session()
        except asyncio.CancelledError:
            print("[JARVIS] Voice loop cancelled.")
            raise
        except Exception as exc:
            print(f"[JARVIS] Session error: {exc!r}. Reconnecting in {_RECONNECT_DELAY}s...")
            await asyncio.sleep(_RECONNECT_DELAY)
