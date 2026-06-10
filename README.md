# JARVIS — Local Voice-First AI Assistant

A local, always-on AI assistant for Windows, powered by the **OpenAI Realtime API**.  
Speak naturally, get instant spoken replies, and let JARVIS control your machine — no wake word required in active mode.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI Server                       │
│  GET /health   POST /stop   background Task: voice loop     │
└────────────────────────────┬────────────────────────────────┘
                             │ asyncio.create_task
┌────────────────────────────▼────────────────────────────────┐
│               Realtime Voice Loop (voice_loop.py)           │
│                                                             │
│  ┌──────────────┐   PCM16@24kHz   ┌──────────────────────┐  │
│  │  sounddevice │ ──base64──────► │  OpenAI Realtime API │  │
│  │  InputStream │                 │  wss://…/v1/realtime │  │
│  └──────────────┘                 │                      │  │
│  ┌──────────────┐   PCM16@24kHz   │  server_vad          │  │
│  │  sounddevice │ ◄─base64─────── │  gpt-4o-realtime-    │  │
│  │  OutputStream│                 │  preview-2024-12-17  │  │
│  └──────────────┘                 └──────────┬───────────┘  │
│                                              │ function_call │
│  ┌───────────────────────────────────────────▼────────────┐  │
│  │                     tools.py                           │  │
│  │  • Workspace file read / write / list                  │  │
│  │  • PowerShell terminal execution                       │  │
│  │  • Weather (Open-Meteo, no key needed)                 │  │
│  │  • Browser control (webbrowser)                        │  │
│  │  • Long-term memory (SQLite → jarvis_memory.db)        │  │
│  │  • Screen vision (Pillow screenshot → GPT-4o Vision)   │  │
│  └────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### Key design decisions

| Concern | Approach |
|---|---|
| **Zero STT/TTS latency** | Single WebSocket to OpenAI Realtime API — audio goes in, audio comes out, no intermediate transcription step |
| **Turn detection** | OpenAI `server_vad` — no client-side energy thresholds to tune |
| **Barge-in** | On `input_audio_buffer.speech_started`, the client-side speaker buffer is drained immediately; the server cancels its own response |
| **Tool results** | Always plain strings — vision tool calls a separate GPT-4o Chat Completions request with the screenshot and returns the text analysis |
| **Long-term memory** | SQLite database (`jarvis_memory.db`) — never pushed to Git; survives restarts |
| **Thread safety** | Speaker buffer is a `threading.Lock`-protected `bytearray` shared between the asyncio event handler and the PortAudio C callback |
| **Reconnection** | Outer retry loop with 5-second backoff; `CancelledError` from `POST /stop` propagates cleanly |

---

## Project Structure

```
jarvis/
├── main.py              # FastAPI entry point — /health, /stop, voice loop task
├── voice_loop.py        # WebSocket Realtime loop (mic → API → speaker + tools)
├── config.py            # Environment variable loader with sensible defaults
├── tools.py             # All callable tools + OpenAI JSON schemas + dispatcher
├── core/
│   ├── agent.py         # Legacy GPT-4o Chat Completions agent (kept as fallback)
│   ├── microphone.py    # Async sounddevice microphone stream wrapper
│   ├── transcriber.py   # Whisper Speech-to-Text wrapper (legacy pipeline)
│   └── tts.py           # OpenAI TTS + barge-in playback (legacy pipeline)
├── run_jarvis.bat        # Convenience launcher (activates venv, starts uvicorn)
├── start_jarvis.vbs      # Silent background launcher (double-click to run headlessly)
├── requirements.txt
├── .env.example          # Safe template — copy to .env and add your key
└── README.md
```

---

## Requirements

- Windows 10 / 11
- Python 3.11 or 3.12
- An OpenAI API key with access to `gpt-4o-realtime-preview-2024-12-17`
- A microphone and speakers/headphones

---

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/YOUR_USERNAME/jarvis.git
cd jarvis
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If you get an execution-policy error, run this first:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure your environment

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `OPENAI_API_KEY` to your key. All other values have working defaults.

### 5. Start JARVIS

```powershell
.\run_jarvis.bat
```

Or to run it silently in the background (no terminal window):

```powershell
wscript start_jarvis.vbs
```

### 6. Verify it's running

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected response: `{"status":"ok","service":"JARVIS"}`

---

## Auto-start on Windows logon (optional)

1. Press `Win + R`, type `shell:startup`, press Enter.
2. Copy `start_jarvis.vbs` into that folder.
3. JARVIS will now start silently every time you log in.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `POST` | `/stop` | Gracefully cancel the voice loop |

---

## Available Tools

JARVIS can use the following tools autonomously during conversation:

| Tool | Description |
|---|---|
| `list_workspace_files` | List all files in the project directory |
| `read_workspace_file` | Read the contents of any workspace file |
| `write_workspace_file` | Create or overwrite a workspace file |
| `execute_terminal_command` | Run a PowerShell command and return output |
| `get_weather` | Fetch current weather for any city (Open-Meteo, no key needed) |
| `open_website` | Open a URL or named site in your default browser |
| `memorize_fact` | Save a fact to long-term SQLite memory |
| `recall_facts` | Retrieve facts from memory by topic |
| `capture_and_analyze_screen` | Take a screenshot and answer questions about it via GPT-4o Vision |

---

## Stopping JARVIS

```powershell
Invoke-RestMethod -Method POST http://127.0.0.1:8000/stop
```

Or just close the terminal window running `run_jarvis.bat`.

---

## Troubleshooting

**`beta_api_shape_disabled` error on connect**  
Ensure `REALTIME_MODEL` is set to the pinned slug `gpt-4o-realtime-preview-2024-12-17`, not the bare alias. The `OpenAI-Beta: realtime=v1` header must not be present (it was removed in the GA migration).

**No audio / microphone not detected**  
Run `python -c "import sounddevice; print(sounddevice.query_devices())"` to list available devices. Set `SOUNDDEVICE_INPUT_DEVICE` in your `.env` if the wrong device is selected.

**`ModuleNotFoundError: Pillow`**  
```powershell
pip install Pillow
```

**`ModuleNotFoundError: websockets`**  
```powershell
pip install "websockets>=12.0"
```
