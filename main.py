"""
Real-Time Speech-to-Speech Machine Translation System
======================================================
Main entry point. Orchestrates the full pipeline:
  Mic → Noise Suppression → VAD → LID → ASR → Translation → TTS → Output
"""

import asyncio
import argparse
import logging
import signal
import sys
from pathlib import Path

from config.settings import Settings
from pipeline.coordinator import PipelineCoordinator
from api.server import create_app
from utils.logger import setup_logger

logger = logging.getLogger(__name__)


async def run_pipeline(settings: Settings):
    """Run the real-time translation pipeline."""
    coordinator = PipelineCoordinator(settings)
    
    try:
        logger.info("🎙️  Initializing pipeline...")
        await coordinator.initialize()
        logger.info("✅  Pipeline ready. Speak now!")
        await coordinator.run()
    except KeyboardInterrupt:
        logger.info("🛑  Shutting down...")
    finally:
        await coordinator.shutdown()


async def run_server(settings: Settings):
    """Run the WebSocket + REST API server."""
    import uvicorn
    app = create_app(settings)
    config = uvicorn.Config(
        app,
        host=settings.server.host,
        port=settings.server.port,
        log_level="info",
        ws_ping_interval=20,
        ws_ping_timeout=10,
    )
    server = uvicorn.Server(config)
    logger.info(f"🌐  API server at http://{settings.server.host}:{settings.server.port}")
    await server.serve()


def main():
    parser = argparse.ArgumentParser(
        description="Real-Time Speech-to-Speech Translation System"
    )
    parser.add_argument(
        "--mode",
        choices=["pipeline", "server", "full"],
        default="full",
        help="Run mode: pipeline-only, server-only, or full (default)",
    )
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logger(debug=args.debug)
    settings = Settings.from_yaml(args.config)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def handle_signal(sig, frame):
        logger.info("Signal received, shutting down...")
        loop.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        if args.mode == "pipeline":
            loop.run_until_complete(run_pipeline(settings))
        elif args.mode == "server":
            loop.run_until_complete(run_server(settings))
        else:  # full
            loop.run_until_complete(
                asyncio.gather(run_pipeline(settings), run_server(settings))
            )
    finally:
        loop.close()


if __name__ == "__main__":
    main()
