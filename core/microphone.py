"""
Async microphone capture using sounddevice.

sounddevice uses a C-level callback thread. We bridge it to the asyncio
event loop via call_soon_threadsafe so audio chunks flow into an
asyncio.Queue that the transcriber can await.
"""

from __future__ import annotations

import asyncio
import sounddevice as sd

import config


class MicrophoneStream:
    """
    Async context manager that captures microphone audio and exposes it
    chunk-by-chunk via the async `read()` method.

    Usage:
        async with MicrophoneStream() as mic:
            while True:
                chunk: bytes = await mic.read()
                await transcriber.send(chunk)
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._stream: sd.InputStream | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._chunk_frames = int(
            config.MIC_SAMPLE_RATE * config.MIC_CHUNK_MS / 1000
        )

    # ------------------------------------------------------------------
    # sounddevice callback (runs in a *non-asyncio* C thread)
    # ------------------------------------------------------------------
    def _sd_callback(self, indata, frames, time_info, status):
        if status:
            # Non-fatal; just log so the user can see clipping/overflow etc.
            print(f"[Mic] sounddevice status: {status}")
        # Copy is mandatory — indata is a view into a recycled buffer.
        raw: bytes = indata.copy().tobytes()
        # Thread-safe hand-off to the asyncio event loop.
        self._loop.call_soon_threadsafe(self._queue.put_nowait, raw)

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------
    async def __aenter__(self) -> "MicrophoneStream":
        self._loop = asyncio.get_running_loop()
        self._stream = sd.InputStream(
            samplerate=config.MIC_SAMPLE_RATE,
            channels=config.MIC_CHANNELS,
            dtype="int16",
            blocksize=self._chunk_frames,
            callback=self._sd_callback,
        )
        self._stream.start()
        print(
            f"[Mic] Opened — {config.MIC_SAMPLE_RATE} Hz, "
            f"{config.MIC_CHUNK_MS} ms chunks, "
            f"device: {sd.query_devices(kind='input')['name']}"
        )
        return self

    async def __aexit__(self, *_) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        print("[Mic] Closed.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    async def read(self) -> bytes:
        """Return the next raw PCM chunk (int16, mono, 16 kHz)."""
        return await self._queue.get()
