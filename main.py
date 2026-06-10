"""
JARVIS — FastAPI server entry point.

Endpoints:
  GET  /health  → liveness probe
  POST /stop    → cancel the voice loop task

Boot the server:
    uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from voice_loop import run_voice_loop

app = FastAPI(
    title="JARVIS",
    description="Local voice-first AI agent",
    version="0.1.0",
)

_loop_task: asyncio.Task | None = None


@app.on_event("startup")
async def startup_event() -> None:
    global _loop_task
    print("[JARVIS] Server started — launching voice loop task.")
    _loop_task = asyncio.create_task(run_voice_loop(), name="jarvis-voice-loop")


@app.get("/health", tags=["meta"])
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "JARVIS"})


@app.post("/stop", tags=["control"])
async def stop() -> JSONResponse:
    global _loop_task
    if _loop_task is None or _loop_task.done():
        return JSONResponse({"message": "Voice loop is not running."})
    _loop_task.cancel()
    try:
        await _loop_task
    except asyncio.CancelledError:
        pass
    _loop_task = None
    return JSONResponse({"message": "Voice loop stopped."})
