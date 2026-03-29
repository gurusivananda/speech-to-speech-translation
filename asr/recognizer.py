"""
asr/recognizer.py
-----------------
Automatic Speech Recognition — converts speech audio to text.

Backends:
  1. Whisper (faster-whisper) – Best accuracy/speed tradeoff, offline, GPU/CPU
  2. Google Speech-to-Text   – Cloud, great accuracy, needs internet
  3. Azure Speech            – Cloud, streaming support
  4. NeMo Conformer          – NVIDIA GPU optimised, ultra-low latency

Whisper is the default:
  - faster-whisper (CTranslate2) is 4-8x faster than original OpenAI Whisper
  - Supports 99 languages
  - Can do LID simultaneously (no separate LID step needed)
  - Runs on CPU (int8) or GPU (float16)
"""

from __future__ import annotations
import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ASRResult:
    text: str
    language: str          # BCP-47 code e.g. "en", "es", "hi"
    confidence: float      # [0, 1]
    latency_ms: float
    segments: list = None  # Word-level timestamps if available


# ─────────────────────── Abstract base ─────────────────────────────

class BaseASR(ABC):
    @abstractmethod
    def transcribe(self, audio: np.ndarray, sr: int, language: Optional[str] = None) -> ASRResult:
        ...

    async def transcribe_async(self, audio: np.ndarray, sr: int, language: Optional[str] = None) -> ASRResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.transcribe, audio, sr, language)


# ─────────────────────── faster-whisper ────────────────────────────

class WhisperASR(BaseASR):
    """
    Uses faster-whisper (CTranslate2 backend).
    Install: pip install faster-whisper

    Model sizes and approx speed (RTF on CPU int8):
      tiny   : ~0.05x real-time (fastest, least accurate)
      base   : ~0.1x real-time  ← good hackathon default
      small  : ~0.3x real-time
      medium : ~1.0x real-time
      large-v3: ~4x real-time  (best accuracy)
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
        models_dir: str = "models",
    ):
        from faster_whisper import WhisperModel
        logger.info(f"Loading Whisper {model_size} on {device} ({compute_type})...")
        t0 = time.time()
        self._model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=models_dir,
        )
        self._beam_size = beam_size
        logger.info(f"✅  Whisper {model_size} ready in {time.time()-t0:.1f}s")

    def transcribe(self, audio: np.ndarray, sr: int, language: Optional[str] = None) -> ASRResult:
        import librosa

        t0 = time.time()

        # Whisper requires 16kHz float32
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        segments, info = self._model.transcribe(
            audio,
            beam_size=self._beam_size,
            language=language,  # None = auto-detect
            vad_filter=False,   # We do our own VAD upstream
            word_timestamps=True,
        )

        # Collect segments (generator)
        seg_list = []
        full_text = []
        for seg in segments:
            full_text.append(seg.text.strip())
            seg_list.append({
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
                "words": [
                    {"word": w.word, "start": w.start, "end": w.end, "prob": w.probability}
                    for w in (seg.words or [])
                ],
            })

        text = " ".join(full_text).strip()
        latency = (time.time() - t0) * 1000

        return ASRResult(
            text=text,
            language=info.language,
            confidence=info.language_probability,
            latency_ms=latency,
            segments=seg_list,
        )


# ─────────────────────── Google Speech ─────────────────────────────

class GoogleASR(BaseASR):
    """
    Google Cloud Speech-to-Text v1.
    Install: pip install google-cloud-speech
    Requires GOOGLE_APPLICATION_CREDENTIALS env var.
    """

    def __init__(self, api_key: Optional[str] = None, language: str = "en-US"):
        from google.cloud import speech
        self._client = speech.SpeechClient()
        self._default_lang = language
        logger.info("✅  Google Speech-to-Text ready")

    def transcribe(self, audio: np.ndarray, sr: int, language: Optional[str] = None) -> ASRResult:
        from google.cloud import speech
        import librosa

        t0 = time.time()
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        audio_int16 = (audio * 32767).astype(np.int16)
        content = audio_int16.tobytes()

        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code=language or self._default_lang,
            enable_automatic_punctuation=True,
        )
        response = self._client.recognize(
            config=config, audio=speech.RecognitionAudio(content=content)
        )

        text = ""
        confidence = 0.0
        for result in response.results:
            alt = result.alternatives[0]
            text += alt.transcript + " "
            confidence = max(confidence, alt.confidence)

        return ASRResult(
            text=text.strip(),
            language=language or self._default_lang,
            confidence=confidence,
            latency_ms=(time.time() - t0) * 1000,
        )


# ─────────────────────── Azure Speech ──────────────────────────────

class AzureASR(BaseASR):
    """
    Azure Cognitive Services Speech SDK.
    Install: pip install azure-cognitiveservices-speech
    """

    def __init__(self, key: str, region: str, language: str = "en-US"):
        import azure.cognitiveservices.speech as sdk
        self._sdk = sdk
        self._key = key
        self._region = region
        self._default_lang = language
        logger.info("✅  Azure Speech ready")

    def transcribe(self, audio: np.ndarray, sr: int, language: Optional[str] = None) -> ASRResult:
        import azure.cognitiveservices.speech as sdk
        import io, wave, librosa

        t0 = time.time()
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        # Write to in-memory WAV
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((audio * 32767).astype(np.int16).tobytes())
        buf.seek(0)

        speech_config = sdk.SpeechConfig(subscription=self._key, region=self._region)
        speech_config.speech_recognition_language = language or self._default_lang
        audio_input = sdk.AudioConfig(stream=sdk.AudioInputStream(buf))
        recognizer = sdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_input)

        result = recognizer.recognize_once_async().get()
        text = result.text if result.reason == sdk.ResultReason.RecognizedSpeech else ""

        return ASRResult(
            text=text,
            language=language or self._default_lang,
            confidence=1.0 if text else 0.0,
            latency_ms=(time.time() - t0) * 1000,
        )


# ─────────────────────── Factory ───────────────────────────────────

class ASREngine:
    """
    Unified ASR interface. Picks backend from config.

    Usage:
        engine = ASREngine(backend="whisper", model_size="base")
        result = await engine.transcribe_async(audio, sr=16000)
    """

    def __init__(self, backend: str = "whisper", **kwargs):
        if backend == "whisper":
            self._asr = WhisperASR(**{
                k: kwargs[k] for k in
                ["model_size", "device", "compute_type", "beam_size", "models_dir"]
                if k in kwargs
            })
        elif backend == "google":
            self._asr = GoogleASR(**{k: kwargs[k] for k in ["api_key", "language"] if k in kwargs})
        elif backend == "azure":
            self._asr = AzureASR(**{k: kwargs[k] for k in ["key", "region", "language"] if k in kwargs})
        else:
            raise ValueError(f"Unknown ASR backend: {backend}")

    async def transcribe_async(self, audio: np.ndarray, sr: int, language: Optional[str] = None) -> ASRResult:
        return await self._asr.transcribe_async(audio, sr, language)
