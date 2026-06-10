"""
Whisper STT — converts raw PCM bytes to text via OpenAI's Whisper API.

Audio is wrapped in an in-memory WAV container (no disk I/O) and sent
to the `whisper-1` endpoint.  The model name and language are read from
config so they can be overridden via env vars without touching code.
"""

from __future__ import annotations

import io
import wave

from openai import AsyncOpenAI

import config


class WhisperTranscriber:
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)

    async def transcribe(self, audio_bytes: bytes) -> str:
        """
        Transcribe raw int16 mono PCM audio captured at MIC_SAMPLE_RATE.

        Returns the recognised text, or an empty string if Whisper found
        nothing (or on a recoverable API error).
        """
        if not audio_bytes:
            return ""

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(config.MIC_CHANNELS)
            wf.setsampwidth(2)           # int16 → 2 bytes per sample
            wf.setframerate(config.MIC_SAMPLE_RATE)
            wf.writeframes(audio_bytes)
        wav_buf.seek(0)
        wav_buf.name = "audio.wav"       # SDK reads this to set Content-Type

        try:
            response = await self._client.audio.transcriptions.create(
                model=config.WHISPER_MODEL,
                file=wav_buf,
                language=config.WHISPER_LANGUAGE,
            )
            return response.text.strip()
        except Exception as exc:
            print(f"[Transcriber] API error: {exc}")
            return ""
