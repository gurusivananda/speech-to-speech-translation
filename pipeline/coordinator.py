"""
pipeline/coordinator.py
-----------------------
The brain of the system.

Orchestrates the full pipeline:
  MicStream → NoiseSuppressor → VADProcessor → ASREngine
      → LanguageIdentifier → TranslationEngine → TTSEngine → AudioPlayer

Design:
  - Each stage runs as an async task
  - Inter-stage communication via asyncio.Queue
  - Results are also broadcast to WebSocket clients via event bus
  - Latency tracked at each stage

Pipeline stages:
  Stage 1: Audio capture + noise suppression (runs in audio thread)
  Stage 2: VAD (runs async, yields utterances)
  Stage 3: ASR + LID (runs in thread pool)
  Stage 4: Translation (runs in thread pool)
  Stage 5: TTS (runs in thread pool)
  Stage 6: Audio playback (runs in audio thread)
"""

from __future__ import annotations
import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Callable, Awaitable

import numpy as np

from config.settings import Settings
from audio.capture import MicrophoneStream
from audio.noise_suppression import NoiseSuppressor
from audio.playback import AudioPlayer
from vad.detector import VADProcessor, Utterance
from asr.recognizer import ASREngine, ASRResult
from asr.language_id import LanguageIdentifier, LIDResult
from translation.engine import TranslationEngine, TranslationResult
from tts.synthesizer import TTSEngine, TTSResult

logger = logging.getLogger(__name__)


@dataclass
class PipelineEvent:
    """Emitted after each pipeline stage for UI/WebSocket streaming."""
    stage: str          # "vad" | "asr" | "lid" | "translation" | "tts"
    timestamp: float = field(default_factory=time.time)
    # Stage-specific fields (populated as pipeline progresses)
    speech_detected: Optional[bool] = None
    transcription: Optional[str] = None
    source_language: Optional[str] = None
    source_language_name: Optional[str] = None
    asr_confidence: Optional[float] = None
    translated_text: Optional[str] = None
    target_language: Optional[str] = None
    tts_audio_b64: Optional[str] = None   # base64 WAV for browser playback
    # Latency tracking
    asr_latency_ms: Optional[float] = None
    translation_latency_ms: Optional[float] = None
    tts_latency_ms: Optional[float] = None
    total_latency_ms: Optional[float] = None
    error: Optional[str] = None


# Type alias for event listeners (WebSocket broadcast etc.)
EventCallback = Callable[[PipelineEvent], Awaitable[None]]


class PipelineCoordinator:
    """
    Coordinates the full real-time translation pipeline.

    Usage:
        coord = PipelineCoordinator(settings)
        await coord.initialize()
        await coord.run()  # Blocks until stopped
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._event_listeners: list[EventCallback] = []
        self._running = False

        # Components (initialised in initialize())
        self._mic: Optional[MicrophoneStream] = None
        self._noise: Optional[NoiseSuppressor] = None
        self._vad: Optional[VADProcessor] = None
        self._lid: Optional[LanguageIdentifier] = None
        self._asr: Optional[ASREngine] = None
        self._translation: Optional[TranslationEngine] = None
        self._tts: Optional[TTSEngine] = None
        self._player: Optional[AudioPlayer] = None

        # Stats
        self._utterance_count = 0
        self._total_pipeline_ms = 0.0

    # ── Lifecycle ──────────────────────────────────────────────────

    async def initialize(self):
        """Load all models and prepare pipeline components."""
        cfg = self.settings

        logger.info("Loading pipeline components...")

        # Noise suppressor
        self._noise = NoiseSuppressor(
            backend=cfg.noise.backend,
            enabled=cfg.noise.enabled,
        )

        # VAD
        self._vad = VADProcessor(
            backend=cfg.vad.backend,
            sample_rate=cfg.audio.sample_rate,
            threshold=cfg.vad.threshold,
            min_speech_ms=cfg.vad.min_speech_ms,
            min_silence_ms=cfg.vad.min_silence_ms,
            webrtc_aggressiveness=cfg.vad.webrtc_aggressiveness,
        )

        # LID
        self._lid = LanguageIdentifier(
            backend=cfg.lid.backend,
            whisper_model=cfg.lid.whisper_model,
            device=cfg.asr.whisper_device,
            confidence_threshold=cfg.lid.confidence_threshold,
            models_dir=cfg.models_dir,
        )

        # ASR
        self._asr = ASREngine(
            backend=cfg.asr.backend,
            model_size=cfg.asr.whisper_model,
            device=cfg.asr.whisper_device,
            compute_type=cfg.asr.whisper_compute_type,
            beam_size=cfg.asr.beam_size,
            models_dir=cfg.models_dir,
        )

        # Translation
        self._translation = TranslationEngine(
            backend=cfg.translation.backend,
            seamless_model=cfg.translation.seamless_model,
            marian_model_dir=cfg.translation.marian_model_dir,
            google_api_key=cfg.translation.google_api_key,
            azure_key=cfg.translation.azure_key,
            azure_region=cfg.translation.azure_region,
        )

        # TTS
        self._tts = TTSEngine(
            backend=cfg.tts.backend,
            coqui_model=cfg.tts.coqui_model,
            coqui_speaker=cfg.tts.coqui_speaker,
            elevenlabs_api_key=cfg.tts.elevenlabs_api_key,
            elevenlabs_voice_id=cfg.tts.elevenlabs_voice_id,
            polly_region=cfg.tts.polly_region,
            polly_voice_id=cfg.tts.polly_voice_id,
            device=cfg.asr.whisper_device,
            speed=cfg.tts.speed,
        )

        # Audio player
        self._player = AudioPlayer(sample_rate=cfg.tts.sample_rate)
        self._player.start()

        logger.info("✅  All pipeline components ready!")

    async def shutdown(self):
        """Gracefully shut down all components."""
        self._running = False
        if self._player:
            self._player.stop()
        logger.info("Pipeline shut down cleanly")

    # ── Event system ────────────────────────────────────────────────

    def add_event_listener(self, callback: EventCallback):
        """Register a listener for pipeline events (e.g., WebSocket broadcast)."""
        self._event_listeners.append(callback)

    async def _emit(self, event: PipelineEvent):
        """Broadcast event to all listeners."""
        for listener in self._event_listeners:
            try:
                await listener(event)
            except Exception as e:
                logger.warning(f"Event listener error: {e}")

    # ── Main pipeline loop ──────────────────────────────────────────

    async def run(self):
        """Run the pipeline until stopped."""
        self._running = True
        cfg = self.settings

        async with MicrophoneStream(
            sample_rate=cfg.audio.sample_rate,
            channels=cfg.audio.channels,
            chunk_ms=cfg.audio.chunk_ms,
            device_index=cfg.audio.device_index,
        ) as mic:
            self._mic = mic

            # Noise suppression wraps the mic stream
            async def suppressed_chunks():
                async for chunk in mic.audio_chunks():
                    clean = self._noise.process(chunk, cfg.audio.sample_rate)
                    if len(clean) > 0:
                        yield clean

            # VAD processes suppressed chunks → yields utterances
            async for utterance in self._vad.process_chunks(suppressed_chunks()):
                if not self._running:
                    break
                # Process each utterance through the rest of the pipeline
                asyncio.create_task(self._process_utterance(utterance))

    async def _process_utterance(self, utterance: Utterance):
        """
        Process one complete speech utterance through:
        LID → ASR → Translation → TTS → Playback

        Each step emits a PipelineEvent for real-time UI updates.
        """
        pipeline_start = time.time()
        cfg = self.settings

        try:
            # ── Step 1: Language ID ─────────────────────────────────
            lid_result: LIDResult = self._lid.detect_from_audio(
                utterance.audio, utterance.sample_rate
            )
            source_lang = cfg.translation.source_language or lid_result.language

            await self._emit(PipelineEvent(
                stage="lid",
                speech_detected=True,
                source_language=source_lang,
                source_language_name=lid_result.language_name,
                asr_confidence=lid_result.confidence,
            ))

            # ── Step 2: ASR ─────────────────────────────────────────
            asr_result: ASRResult = await self._asr.transcribe_async(
                utterance.audio, utterance.sample_rate, language=source_lang
            )

            if not asr_result.text.strip():
                logger.debug("ASR returned empty text, skipping")
                return

            logger.info(f"🗣️  [{source_lang}] {asr_result.text!r} ({asr_result.latency_ms:.0f}ms)")

            # Refine LID using transcribed text
            lid_final = self._lid.detect_from_text(asr_result.text, lid_result)
            source_lang = cfg.translation.source_language or lid_final.language

            await self._emit(PipelineEvent(
                stage="asr",
                transcription=asr_result.text,
                source_language=source_lang,
                source_language_name=lid_final.language_name,
                asr_confidence=asr_result.confidence,
                asr_latency_ms=asr_result.latency_ms,
            ))

            # ── Step 3: Translation ──────────────────────────────────
            target_lang = cfg.translation.target_language
            trans_result: TranslationResult = await self._translation.translate_async(
                asr_result.text, source_lang, target_lang
            )

            logger.info(f"🌐  [{target_lang}] {trans_result.translated_text!r} ({trans_result.latency_ms:.0f}ms)")

            await self._emit(PipelineEvent(
                stage="translation",
                transcription=asr_result.text,
                source_language=source_lang,
                translated_text=trans_result.translated_text,
                target_language=target_lang,
                translation_latency_ms=trans_result.latency_ms,
            ))

            # ── Step 4: TTS ──────────────────────────────────────────
            tts_result: TTSResult = await self._tts.synthesize_async(
                trans_result.translated_text, target_lang
            )

            logger.info(f"🔊  TTS ready ({tts_result.latency_ms:.0f}ms, {len(tts_result.audio)/tts_result.sample_rate:.1f}s audio)")

            # ── Step 5: Playback ─────────────────────────────────────
            if len(tts_result.audio) > 0:
                await self._player.play_async(tts_result.audio, tts_result.sample_rate)

            # ── Final event with full telemetry ──────────────────────
            total_ms = (time.time() - pipeline_start) * 1000
            self._utterance_count += 1
            self._total_pipeline_ms += total_ms

            # Encode audio as base64 WAV for browser playback
            import base64, io, soundfile as sf
            audio_buf = io.BytesIO()
            sf.write(audio_buf, tts_result.audio, tts_result.sample_rate, format="WAV")
            audio_b64 = base64.b64encode(audio_buf.getvalue()).decode()

            await self._emit(PipelineEvent(
                stage="tts",
                transcription=asr_result.text,
                source_language=source_lang,
                source_language_name=lid_final.language_name,
                translated_text=trans_result.translated_text,
                target_language=target_lang,
                tts_audio_b64=audio_b64,
                asr_latency_ms=asr_result.latency_ms,
                translation_latency_ms=trans_result.latency_ms,
                tts_latency_ms=tts_result.latency_ms,
                total_latency_ms=total_ms,
            ))

            logger.info(
                f"✅  Pipeline complete: {total_ms:.0f}ms total | "
                f"ASR={asr_result.latency_ms:.0f}ms | "
                f"Trans={trans_result.latency_ms:.0f}ms | "
                f"TTS={tts_result.latency_ms:.0f}ms"
            )

        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            await self._emit(PipelineEvent(stage="error", error=str(e)))

    # ── Stats ───────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        avg = self._total_pipeline_ms / max(1, self._utterance_count)
        return {
            "utterances_processed": self._utterance_count,
            "avg_pipeline_latency_ms": round(avg, 1),
        }
