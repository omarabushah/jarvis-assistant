"""
JARVIS workspace tools — files, terminal, weather, browser, memory, and vision.

Return types
────────────
  Most tools return str.
  capture_and_analyze_screen returns a _VisionPayload dict when successful
  (or a plain str error message on failure).  core/agent.py detects the
  dict sentinel and injects the image as a user message so GPT-4o can
  see the screen; all other callers can treat the return value as str.

Security
────────
  File tools:    path-traversal protection via _safe_path().
  Terminal tool: PowerShell with 30-second timeout; runs as current user.
  Memory tool:   SQLite database stored inside the workspace.
  Vision tool:   screenshot captured via Pillow — requires `pip install Pillow`.
"""

from __future__ import annotations

import base64
import io
import json
import sqlite3
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

try:
    from PIL import Image, ImageGrab
    _PILLOW_OK = True
except ImportError:
    _PILLOW_OK = False

# Workspace root = wherever this file lives.
WORKSPACE = Path(__file__).parent.resolve()

# Directories never exposed to the model.
_SKIP_DIRS = {".venv", "__pycache__", ".git", ".mypy_cache", ".pytest_cache"}

_TERMINAL_TIMEOUT = 30          # seconds
_OUTPUT_MAX_CHARS = 4_000       # truncate noisy output before it hits the model


# ── Path helper ───────────────────────────────────────────────────────────────

def _safe_path(filename: str) -> Path:
    """Resolve filename inside WORKSPACE, rejecting path-traversal attempts."""
    resolved = (WORKSPACE / filename).resolve()
    if not str(resolved).startswith(str(WORKSPACE)):
        raise ValueError(f"'{filename}' is outside the workspace — access denied.")
    return resolved


# ── File tools ────────────────────────────────────────────────────────────────

def list_workspace_files() -> str:
    """Return a newline-separated list of all source files in the workspace."""
    entries: list[str] = []
    for path in sorted(WORKSPACE.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        entries.append(str(path.relative_to(WORKSPACE)))
    return "\n".join(entries) if entries else "(workspace is empty)"


def read_workspace_file(filename: str) -> str:
    """Return the UTF-8 text content of filename."""
    try:
        return _safe_path(filename).read_text(encoding="utf-8")
    except ValueError as exc:
        return f"Error: {exc}"
    except FileNotFoundError:
        return f"Error: '{filename}' does not exist."
    except Exception as exc:
        return f"Error reading '{filename}': {exc}"


def write_workspace_file(filename: str, content: str) -> str:
    """Write content to filename, creating parent directories as needed."""
    try:
        path = _safe_path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content):,} characters to '{filename}'."
    except ValueError as exc:
        return f"Error: {exc}"
    except Exception as exc:
        return f"Error writing '{filename}': {exc}"


# ── Long-term memory (SQLite) ─────────────────────────────────────────────────

_DB_PATH = WORKSPACE / "jarvis_memory.db"


def _init_memory_db() -> None:
    """Create the user_memory table if it doesn't already exist."""
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_memory (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                topic     TEXT    NOT NULL,
                details   TEXT    NOT NULL,
                timestamp TEXT    NOT NULL
            )
        """)


_init_memory_db()   # Runs once at import time — safe, idempotent.


def memorize_fact(topic: str, details: str) -> str:
    """
    Persist a fact about the user, their preferences, or their projects.
    Stored with an ISO-8601 timestamp for ordering and audit.
    """
    try:
        ts = datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(_DB_PATH) as conn:
            conn.execute(
                "INSERT INTO user_memory (topic, details, timestamp) VALUES (?, ?, ?)",
                (topic.strip(), details.strip(), ts),
            )
        return f"Memorized: [{topic}] {details}"
    except Exception as exc:
        return f"Error saving to memory: {exc}"


def recall_facts(topic: str) -> str:
    """
    Search memory by topic keyword (case-insensitive substring match).
    Pass "all" to retrieve the 20 most recent entries.
    """
    try:
        with sqlite3.connect(_DB_PATH) as conn:
            q = topic.strip().lower()
            if q in ("", "all", "everything"):
                rows = conn.execute(
                    "SELECT topic, details, timestamp FROM user_memory "
                    "ORDER BY timestamp DESC LIMIT 20"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT topic, details, timestamp FROM user_memory "
                    "WHERE topic LIKE ? OR details LIKE ? "
                    "ORDER BY timestamp DESC LIMIT 10",
                    (f"%{topic}%", f"%{topic}%"),
                ).fetchall()

        if not rows:
            return f"No memories found for '{topic}'."

        return "\n".join(f"[{r[2][:10]}] {r[0]}: {r[1]}" for r in rows)
    except Exception as exc:
        return f"Error reading memory: {exc}"


# ── Terminal tool ─────────────────────────────────────────────────────────────

def execute_terminal_command(command: str) -> str:
    """
    Run command in a PowerShell process inside the workspace directory.

    Uses powershell.exe directly (not cmd.exe) so native PS cmdlets work.
    stdout and stderr are both captured, decoded as UTF-8, and combined
    into the return string.  Output is truncated at _OUTPUT_MAX_CHARS to
    avoid flooding the context window with ls -R style dumps.
    """
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ],
            capture_output=True,
            timeout=_TERMINAL_TIMEOUT,
            cwd=str(WORKSPACE),
        )
        stdout = result.stdout.decode("utf-8", errors="replace").strip()
        stderr = result.stderr.decode("utf-8", errors="replace").strip()

        parts: list[str] = []
        if stdout:
            parts.append(stdout)
        if stderr:
            parts.append(f"[stderr]\n{stderr}")

        combined = "\n".join(parts) if parts else "(no output)"

        if len(combined) > _OUTPUT_MAX_CHARS:
            combined = combined[:_OUTPUT_MAX_CHARS] + "\n... [output truncated]"

        return f"Exit code: {result.returncode}\n{combined}"

    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {_TERMINAL_TIMEOUT} seconds."
    except FileNotFoundError:
        return "Error: powershell.exe not found."
    except Exception as exc:
        return f"Error executing command: {exc}"


# ── Weather tool ─────────────────────────────────────────────────────────────

# WMO Weather Interpretation Codes → human-readable descriptions.
# Full table: https://open-meteo.com/en/docs#weathervariables
_WMO: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "freezing fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    56: "light freezing drizzle", 57: "heavy freezing drizzle",
    61: "light rain", 63: "moderate rain", 65: "heavy rain",
    66: "light freezing rain", 67: "heavy freezing rain",
    71: "light snowfall", 73: "moderate snowfall", 75: "heavy snowfall",
    77: "snow grains",
    80: "light rain showers", 81: "moderate rain showers", 82: "heavy rain showers",
    85: "light snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}

_HTTP_TIMEOUT = 10   # seconds for each weather API call


def _wmo_description(code: int) -> str:
    return _WMO.get(code, f"weather code {code}")


def get_weather(location: str) -> str:
    """
    Fetch current weather and today's forecast for any city using Open-Meteo.
    No API key required.  Returns a speakable one-paragraph summary.
    """
    try:
        # Step 1 — geocode the city name to lat/lon
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode({
                "name": location,
                "count": 1,
                "language": "en",
                "format": "json",
            })
        )
        with urllib.request.urlopen(geo_url, timeout=_HTTP_TIMEOUT) as resp:
            geo = json.loads(resp.read())

        if not geo.get("results"):
            return f"I couldn't find a location called '{location}'. Try a city name."

        place = geo["results"][0]
        lat, lon = place["latitude"], place["longitude"]
        city = place.get("name", location)
        country = place.get("country", "")
        display = f"{city}, {country}" if country else city

        # Step 2 — fetch current conditions + today's high/low
        # Commas in parameter values are left unencoded (Open-Meteo accepts both).
        weather_url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,apparent_temperature,"
            "relative_humidity_2m,wind_speed_10m,weather_code"
            "&daily=temperature_2m_max,temperature_2m_min,weather_code"
            "&forecast_days=1&timezone=auto"
        )
        with urllib.request.urlopen(weather_url, timeout=_HTTP_TIMEOUT) as resp:
            data = json.loads(resp.read())

        cur = data["current"]
        day = data["daily"]

        temp       = cur["temperature_2m"]
        feels_like = cur["apparent_temperature"]
        humidity   = cur["relative_humidity_2m"]
        wind_kph   = cur["wind_speed_10m"]
        condition  = _wmo_description(cur["weather_code"])
        high       = day["temperature_2m_max"][0]
        low        = day["temperature_2m_min"][0]

        return (
            f"Current weather in {display}: {condition}. "
            f"Temperature is {temp}°C, feels like {feels_like}°C. "
            f"Today's high {high}°C, low {low}°C. "
            f"Humidity {humidity}%, wind {wind_kph} km/h."
        )

    except urllib.error.URLError as exc:
        return f"Weather fetch failed — network error: {exc.reason}"
    except Exception as exc:
        return f"Error fetching weather: {exc}"


# ── Browser tool ──────────────────────────────────────────────────────────────

# Common shortcut names → canonical URLs.
# GPT-4o normalises user intent ("open youtube", "go to gmail", etc.)
# to a clean name before calling this tool.
_SITE_MAP: dict[str, str] = {
    "youtube":       "https://www.youtube.com",
    "google":        "https://www.google.com",
    "gmail":         "https://mail.google.com",
    "google maps":   "https://maps.google.com",
    "maps":          "https://maps.google.com",
    "github":        "https://www.github.com",
    "twitter":       "https://www.twitter.com",
    "x":             "https://www.x.com",
    "reddit":        "https://www.reddit.com",
    "netflix":       "https://www.netflix.com",
    "spotify":       "https://www.spotify.com",
    "amazon":        "https://www.amazon.com",
    "chatgpt":       "https://chat.openai.com",
    "openai":        "https://www.openai.com",
    "linkedin":      "https://www.linkedin.com",
    "stackoverflow": "https://stackoverflow.com",
    "facebook":      "https://www.facebook.com",
    "instagram":     "https://www.instagram.com",
    "twitch":        "https://www.twitch.tv",
    "discord":       "https://discord.com",
    "moodle":        "https://moodle.org",
    "wikipedia":     "https://www.wikipedia.org",
    "cursor":        "https://www.cursor.com",
}


def open_website(url_or_name: str) -> str:
    """
    Open a website in the system's default browser.

    Accepts a shortcut name ("youtube", "gmail") or any full/partial URL.
    Partial URLs are prefixed with https:// automatically.
    Returns a short confirmation string for JARVIS to read aloud.
    """
    raw = url_or_name.strip()
    key = raw.lower()

    if key in _SITE_MAP:
        url = _SITE_MAP[key]
        display = raw.title()
    elif raw.startswith(("http://", "https://")):
        url = raw
        display = raw
    else:
        url = "https://" + raw
        display = raw

    try:
        webbrowser.open(url)
        return f"Opened {display} in your browser."
    except Exception as exc:
        return f"Error opening browser: {exc}"


# ── Vision tool ───────────────────────────────────────────────────────────────

# Sentinel key that core/agent.py checks to detect a vision payload.
_VISION_KEY = "_vision"

_VISION_MAX_WIDTH = 1_280   # Resize before encoding; keeps JPEG under ~400 KB.
_VISION_QUALITY   = 85      # JPEG quality — good balance of clarity vs. size.


def capture_and_analyze_screen(user_question: str) -> dict | str:
    """
    Silently capture the primary monitor and return a vision payload.

    On success returns:
        {"_vision": True, "question": str, "image_b64": str, "mime": "image/jpeg"}

    core/agent.py detects the _vision sentinel and injects the image into
    the conversation as a user message with image_url content so GPT-4o
    can see the screen.

    On failure (Pillow missing or OS error) returns a plain error string.
    """
    if not _PILLOW_OK:
        return (
            "Pillow is not installed — cannot capture screen. "
            r"Fix: .venv\Scripts\pip install Pillow"
        )
    try:
        img: Image.Image = ImageGrab.grab(all_screens=False)  # primary monitor

        if img.width > _VISION_MAX_WIDTH:
            ratio = _VISION_MAX_WIDTH / img.width
            img = img.resize(
                (_VISION_MAX_WIDTH, int(img.height * ratio)),
                Image.LANCZOS,
            )

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=_VISION_QUALITY)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return {
            _VISION_KEY: True,
            "question": user_question or "What do you see on the screen?",
            "image_b64": img_b64,
            "mime": "image/jpeg",
        }
    except Exception as exc:
        return f"Error capturing screen: {exc}"


# ── OpenAI tool schemas ───────────────────────────────────────────────────────

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": (
                "List every source file in the JARVIS project directory. "
                "Returns newline-separated relative paths. "
                "Call this first before reading a specific file."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": (
                "Read the full text content of a file in the workspace. "
                "Use this to inspect source code, configs, or any text file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": (
                            "Relative path from the workspace root, "
                            "e.g. 'main.py' or 'core/agent.py'."
                        ),
                    },
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_workspace_file",
            "description": (
                "Write or completely overwrite a file in the workspace. "
                "Creates any missing parent directories automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Relative path from the workspace root.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The full text content to write.",
                    },
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_terminal_command",
            "description": (
                "Execute a PowerShell command on the Windows machine and return "
                "its stdout and stderr. Commands run inside the JARVIS workspace "
                "directory with a 30-second timeout. Use this to run scripts, "
                "query system information, install packages, compile code, "
                "or perform any shell operation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "The PowerShell command or expression to run, "
                            "e.g. 'python --version', 'Get-Process', "
                            "'pip list', 'dir', 'python script.py'."
                        ),
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get the current weather conditions and today's forecast for any "
                "city or location. Uses Open-Meteo — no API key required. "
                "Returns a speakable summary with temperature, conditions, "
                "high/low, humidity, and wind speed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": (
                            "City name or location to look up, "
                            "e.g. 'London', 'New York', 'Tokyo', 'Dubai'."
                        ),
                    },
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_website",
            "description": (
                "Open a website in the user's default browser. "
                "Accepts a well-known site name ('youtube', 'gmail', 'reddit', "
                "'github', 'netflix', 'spotify', 'moodle', 'chatgpt', etc.) "
                "or any full URL. Use this whenever the user says "
                "'open', 'go to', 'launch', or 'show me' followed by a site."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url_or_name": {
                        "type": "string",
                        "description": (
                            "A recognised shortcut name (e.g. 'youtube', 'gmail') "
                            "or a full URL (e.g. 'https://www.example.com'). "
                            "Pass the name in lowercase."
                        ),
                    },
                },
                "required": ["url_or_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memorize_fact",
            "description": (
                "Save a fact to JARVIS's long-term memory (persisted in SQLite). "
                "Use this whenever the user shares a preference, project name, "
                "personal detail, deadline, or anything worth remembering across "
                "sessions. Examples: topic='name', details='Omar'; "
                "topic='preferred editor', details='Cursor'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": (
                            "Short category label for the fact, "
                            "e.g. 'name', 'project', 'preference', 'deadline'."
                        ),
                    },
                    "details": {
                        "type": "string",
                        "description": "The full detail to remember.",
                    },
                },
                "required": ["topic", "details"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_facts",
            "description": (
                "Retrieve facts from long-term memory by keyword search. "
                "Call this at the start of personal or project-related conversations "
                "to personalise responses. Pass 'all' to see the 20 most recent memories."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": (
                            "Keyword to search by topic or detail content. "
                            "Pass 'all' to retrieve recent memories."
                        ),
                    },
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "capture_and_analyze_screen",
            "description": (
                "Take a silent screenshot of the user's primary monitor and "
                "visually analyse it with GPT-4o Vision. Use whenever the user "
                "says 'look at my screen', 'what do you see', 'what's this error', "
                "or asks about anything currently visible on their display."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The specific question to answer about the screen, "
                            "e.g. 'What is causing this error?' or "
                            "'What application is open?'"
                        ),
                    },
                },
                "required": ["user_question"],
            },
        },
    },
]


# ── Dispatcher ────────────────────────────────────────────────────────────────

def execute_tool(name: str, arguments: dict) -> str | dict:
    """
    Dispatch a tool call by name and return its result.

    Returns str for all tools except capture_and_analyze_screen, which
    returns a dict vision payload on success (or str on error).
    core/agent.py detects the dict and handles it specially.
    """
    try:
        if name == "list_workspace_files":
            return list_workspace_files()
        if name == "read_workspace_file":
            return read_workspace_file(arguments["filename"])
        if name == "write_workspace_file":
            return write_workspace_file(arguments["filename"], arguments["content"])
        if name == "execute_terminal_command":
            return execute_terminal_command(arguments["command"])
        if name == "get_weather":
            return get_weather(arguments["location"])
        if name == "open_website":
            return open_website(arguments["url_or_name"])
        if name == "memorize_fact":
            return memorize_fact(arguments["topic"], arguments["details"])
        if name == "recall_facts":
            return recall_facts(arguments["topic"])
        if name == "capture_and_analyze_screen":
            return capture_and_analyze_screen(arguments["user_question"])
        return f"Error: Unknown tool '{name}'."
    except Exception as exc:
        return f"Error executing '{name}': {exc}"
