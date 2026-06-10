"""
OpenAI TTS — converts text to speech and plays it through the default
output device using sounddevice.

Playback is driven by an sd.OutputStream with a sample-feeding callback
rather than the simpler sd.play() so that stop() can abort mid-sentence
immediately — essential for barge-in / voice interruption support.

Thread safety: _current_stream is written by the executor thread that
runs _play_audio() and read by the asyncio thread via stop().  A
threading.Lock guards the reference.
"""

from __future__ import annotations

import asyncio
import threading

import numpy as np
import sounddevice as sd
from openai import AsyncOpenAI

import config

_TTS_SAMPLE_RATE = 24_000   # OpenAI PCM output is always 24 kHz mono


class OpenAITTS:
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)
        self.is_speaking = False
        self._current_stream: sd.OutputStream | None = None
        self._stream_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Playback (runs in a thread-pool executor so it never blocks asyncio)
    # ------------------------------------------------------------------

    def _play_audio(self, audio: np.ndarray) -> None:
        """
        Feed `audio` (float32, mono, 24 kHz) into an OutputStream frame
        by frame.  Blocks until the stream finishes or stop() is called.
        """
        done = threading.Event()
        pos = 0
        n = len(audio)

        def _callback(outdata: np.ndarray, frames: int, _time, _status) -> None:
            nonlocal pos
            take = min(frames, n - pos)
            outdata[:take, 0] = audio[pos : pos + take]
            if take < frames:
                outdata[take:] = 0.0      # Pad silence at end
            pos += take
            if pos >= n:
                raise sd.CallbackStop     # Signal natural end of stream

        with sd.OutputStream(
            samplerate=_TTS_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=_callback,
            finished_callback=done.set,  # Fires on CallbackStop OR abort()
        ) as stream:
            with self._stream_lock:
                self._current_stream = stream
            done.wait()                   # Block until finished or aborted

        with self._stream_lock:
            self._current_stream = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def speak(self, text: str) -> None:
        """
        Synthesise `text` and play it to completion before returning.
        Sets `is_speaking = True` for the duration.
        Can be interrupted at any moment by calling stop().
        """
        text = text.strip()
        if not text:
            return

        self.is_speaking = True
        try:
            response = await self._client.audio.speech.create(
                model=config.TTS_MODEL,
                voice=config.TTS_VOICE,
                input=text,
                response_format="pcm",
            )
            # Normalise int16 PCM → float32 [-1, 1] for sounddevice
            audio = np.frombuffer(response.content, dtype=np.int16).astype(np.float32)
            audio /= 32768.0

            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._play_audio, audio)
        except Exception as exc:
            print(f"[TTS] Error: {exc}")
        finally:
            self.is_speaking = False

    def stop(self) -> None:
        """
        Abort playback immediately (used for barge-in).

        Calls stream.abort() which drops any buffered audio, triggers the
        finished_callback, and causes _play_audio() to return within
        milliseconds.  speak() will then return promptly via the executor.
        """
        with self._stream_lock:
            stream = self._current_stream
        if stream is not None and stream.active:
            stream.abort()
        self.is_speaking = False
