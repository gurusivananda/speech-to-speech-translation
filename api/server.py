"""
api/server.py
-------------
FastAPI server that exposes:
  1. REST endpoint: GET /api/status
  2. REST endpoint: POST /api/translate  (single text translation, for testing)
  3. WebSocket: /ws/translate             (real-time audio streaming)
  4. Static: /                            (serves the React UI)

WebSocket protocol:
  Client → Server: JSON {"type": "config", "target_language": "es"}
                   Binary: raw PCM float32 audio chunks

  Server → Client: JSON PipelineEvent objects (one per pipeline stage)

CORS is enabled for local development.
"""

from __future__ import annotations
import asyncio
import base64
import json
import logging
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config.settings import Settings
from pipeline.coordinator import PipelineCoordinator, PipelineEvent

logger = logging.getLogger(__name__)


# ─────────────────────── Pydantic models ────────────────────────────

class TranslateRequest(BaseModel):
    text: str
    source_language: str = "auto"
    target_language: str = "en"


class StatusResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    uptime_seconds: float
    utterances_processed: int
    avg_latency_ms: float


# ─────────────────────── App factory ────────────────────────────────

def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(
        title="Real-Time Speech Translation API",
        description="End-to-end real-time speech-to-speech machine translation",
        version="1.0.0",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Shared state
    _start_time = time.time()
    _coordinator: PipelineCoordinator = PipelineCoordinator(settings)
    _ws_clients: set[WebSocket] = set()
    _initialized = False

    async def broadcast_event(event: PipelineEvent):
        """Broadcast pipeline events to all connected WebSocket clients."""
        nonlocal _ws_clients
        if not _ws_clients:
            return
        payload = json.dumps(event.__dict__, default=str)
        dead = set()
        for ws in _ws_clients:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.add(ws)
        _ws_clients -= dead

    @app.on_event("startup")
    async def startup():
        nonlocal _initialized
        _coordinator.add_event_listener(broadcast_event)
        await _coordinator.initialize()
        _initialized = True
        # Start pipeline in background
        asyncio.create_task(_coordinator.run())
        logger.info("🚀  Pipeline running in background")

    @app.on_event("shutdown")
    async def shutdown():
        await _coordinator.shutdown()

    # ── REST endpoints ────────────────────────────────────────────

    @app.get("/api/status", response_model=StatusResponse)
    async def status():
        stats = _coordinator.get_stats()
        return StatusResponse(
            status="running" if _initialized else "initializing",
            uptime_seconds=round(time.time() - _start_time, 1),
            utterances_processed=stats["utterances_processed"],
            avg_latency_ms=stats["avg_pipeline_latency_ms"],
        )

    @app.post("/api/translate")
    async def translate_text(req: TranslateRequest):
        """Translate text (no audio). Useful for testing the translation module."""
        from translation.engine import TranslationEngine
        engine = TranslationEngine(backend=settings.translation.backend)
        result = await engine.translate_async(req.text, req.source_language, req.target_language)
        return {
            "original": result.original_text,
            "translated": result.translated_text,
            "source_language": result.source_language,
            "target_language": result.target_language,
            "latency_ms": result.latency_ms,
        }

    @app.get("/api/languages")
    async def list_languages():
        """Return supported languages."""
        from asr.language_id import LANGUAGE_NAMES
        return {"languages": [{"code": k, "name": v} for k, v in sorted(LANGUAGE_NAMES.items(), key=lambda x: x[1])]}

    @app.get("/api/devices")
    async def list_devices():
        """List available audio input devices."""
        from audio.capture import list_audio_devices
        return {"devices": list_audio_devices()}

    # ── WebSocket endpoint ─────────────────────────────────────────

    @app.websocket("/ws/translate")
    async def ws_translate(websocket: WebSocket):
        """
        WebSocket endpoint for real-time translation.

        The server broadcasts PipelineEvent JSON messages to all clients.
        Clients can send JSON config messages to adjust settings.
        """
        await websocket.accept()
        _ws_clients.add(websocket)
        logger.info(f"WS client connected. Total: {len(_ws_clients)}")

        try:
            # Send initial status
            await websocket.send_json({
                "type": "connected",
                "message": "Pipeline ready. Speak!",
                "settings": {
                    "target_language": settings.translation.target_language,
                    "asr_backend": settings.asr.backend,
                    "translation_backend": settings.translation.backend,
                    "tts_backend": settings.tts.backend,
                }
            })

            # Listen for client config messages
            while True:
                try:
                    data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                    msg = json.loads(data)
                    if msg.get("type") == "config":
                        if "target_language" in msg:
                            settings.translation.target_language = msg["target_language"]
                            logger.info(f"Target language changed to: {msg['target_language']}")
                        await websocket.send_json({"type": "config_ack", "applied": msg})
                except asyncio.TimeoutError:
                    # Send keepalive ping
                    await websocket.send_json({"type": "ping", "timestamp": time.time()})
        except WebSocketDisconnect:
            logger.info("WS client disconnected")
        except Exception as e:
            logger.error(f"WS error: {e}")
        finally:
            _ws_clients.discard(websocket)

    # ── Static files (UI) ──────────────────────────────────────────
    ui_dir = Path(__file__).parent.parent / "ui" / "dist"
    if ui_dir.exists():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="static")
    else:
        @app.get("/")
        async def root():
            return {"message": "Speech Translation API running. UI not built yet.", "docs": "/docs"}

    return app
