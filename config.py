import os
from dotenv import load_dotenv

load_dotenv()

# ── Required ──────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing from the environment!")

# ── Models ────────────────────────────────────────────────────────────────────
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-1")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "en")
TTS_MODEL = os.getenv("TTS_MODEL", "tts-1")
TTS_VOICE = os.getenv("TTS_VOICE", "onyx")

# ── Realtime API ───────────────────────────────────────────────────────────────
# Voices available in the Realtime API: alloy, ash, ballad, coral, echo,
# sage, shimmer, verse.  "echo" and "ash" are closest to JARVIS.
REALTIME_MODEL = os.getenv("REALTIME_MODEL", "gpt-4o-realtime-preview-2024-12-17")
REALTIME_VOICE = os.getenv("REALTIME_VOICE", "echo")

# ── Microphone ────────────────────────────────────────────────────────────────
MIC_SAMPLE_RATE = int(os.getenv("MIC_SAMPLE_RATE", 16000))
MIC_CHANNELS = int(os.getenv("MIC_CHANNELS", 1))
MIC_CHUNK_MS = int(os.getenv("MIC_CHUNK_MS", 30))

# ── VAD ───────────────────────────────────────────────────────────────────────
VAD_SPEECH_THRESHOLD = int(os.getenv("VAD_SPEECH_THRESHOLD", 400))
VAD_SILENCE_THRESHOLD = int(os.getenv("VAD_SILENCE_THRESHOLD", 200))
VAD_SILENCE_TIMEOUT_MS = int(os.getenv("VAD_SILENCE_TIMEOUT_MS", 900))
VAD_PRE_SPEECH_MS = int(os.getenv("VAD_PRE_SPEECH_MS", 300))
VAD_MIN_SPEECH_MS = int(os.getenv("VAD_MIN_SPEECH_MS", 300))

# ── Server ────────────────────────────────────────────────────────────────────
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", 8000))