"""
tts/synthesizer.py
------------------
Text-to-Speech — converts translated text to audio.

Backends:
  1. Coqui XTTS v2  – Best quality offline multilingual TTS (~1.8GB model)
  2. VITS           – Fast offline neural TTS, language-specific models
  3. gTTS           – Google Text-to-Speech (basic, free, needs internet)
  4. ElevenLabs     – Premium cloud, ultra-realistic voices
  5. Amazon Polly   – Good cloud TTS, many voices and languages

Coqui XTTS v2 recommended:
  - Multilingual (16+ languages)
  - Voice cloning capability
  - Good quality, runs offline
  - ~200ms latency on GPU, ~1-3s on CPU

For hackathon MVP: gTTS (no model download needed)
For production: Coqui XTTS v2 or ElevenLabs
"""

from __future__ import annotations
import asyncio
import io
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Maps BCP-47 → gTTS language codes
GTTS_LANG_MAP = {
    "en": "en", "es": "es", "fr": "fr", "de": "de",
    "it": "it", "pt": "pt", "ru": "ru", "zh": "zh-CN",
    "ja": "ja", "ko": "ko", "ar": "ar", "hi": "hi",
    "nl": "nl", "pl": "pl", "tr": "tr", "vi": "vi",
    "th": "th", "sv": "sv", "da": "da", "fi": "fi",
}

# Maps BCP-47 → Coqui/XTTS language names
COQUI_LANG_MAP = {
    "en": "en", "es": "es", "fr": "fr", "de": "de",
    "it": "it", "pt": "pt", "pl": "pl", "tr": "tr",
    "ru": "ru", "nl": "nl", "cs": "cs", "ar": "ar",
    "zh": "zh-cn", "ja": "ja", "ko": "ko", "hu": "hu",
}


@dataclass
class TTSResult:
    audio: np.ndarray      # float32 PCM [-1, 1]
    sample_rate: int
    latency_ms: float
    text: str


# ─────────────────────── Abstract base ─────────────────────────────

class BaseTTS(ABC):
    @abstractmethod
    def synthesize(self, text: str, language: str) -> TTSResult:
        ...

    async def synthesize_async(self, text: str, language: str) -> TTSResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.synthesize, text, language)


# ─────────────────────── Coqui XTTS v2 ─────────────────────────────

class CoquiTTS(BaseTTS):
    """
    Coqui XTTS v2 — multilingual neural TTS.
    Install: pip install TTS
    ~1.8GB model download on first use.
    """

    def __init__(self, model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
                 speaker: Optional[str] = None, device: str = "cpu", speed: float = 1.0):
        from TTS.api import TTS
        logger.info(f"Loading Coqui TTS ({model_name})...")
        t0 = time.time()
        self._tts = TTS(model_name=model_name, progress_bar=False)
        self._tts.to(device)
        self._speaker = speaker
        self._speed = speed
        self._sr = 24000  # XTTS outputs 24kHz
        logger.info(f"✅  Coqui TTS ready in {time.time()-t0:.1f}s")

    def synthesize(self, text: str, language: str) -> TTSResult:
        t0 = time.time()
        lang_code = COQUI_LANG_MAP.get(language, "en")

        # Generate audio (returns list of samples)
        wav = self._tts.tts(
            text=text,
            language=lang_code,
            speaker=self._speaker,
            speed=self._speed,
        )
        audio = np.array(wav, dtype=np.float32)

        return TTSResult(
            audio=audio,
            sample_rate=self._sr,
            latency_ms=(time.time() - t0) * 1000,
            text=text,
        )


# ─────────────────────── gTTS (simple fallback) ─────────────────────

class GTTSSynthesizer(BaseTTS):
    """
    Google Text-to-Speech (free, cloud, no API key needed).
    Install: pip install gTTS pydub
    Quality: decent, not natural-sounding but fast.
    Good for MVP/demos.
    """

    def __init__(self, slow: bool = False):
        try:
            import gtts  # noqa
            import pydub  # noqa
            logger.info("✅  gTTS ready")
        except ImportError:
            raise RuntimeError("Install: pip install gTTS pydub")
        self._slow = slow

    def synthesize(self, text: str, language: str) -> TTSResult:
        from gtts import gTTS
        from pydub import AudioSegment
        import io

        t0 = time.time()
        lang_code = GTTS_LANG_MAP.get(language, "en")

        tts = gTTS(text=text, lang=lang_code, slow=self._slow)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)

        # Decode MP3 → numpy
        seg = AudioSegment.from_mp3(buf)
        seg = seg.set_frame_rate(22050).set_channels(1)
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        samples /= 32768.0  # int16 → float32

        return TTSResult(
            audio=samples,
            sample_rate=22050,
            latency_ms=(time.time() - t0) * 1000,
            text=text,
        )


# ─────────────────────── ElevenLabs ────────────────────────────────

class ElevenLabsTTS(BaseTTS):
    """
    ElevenLabs — premium ultra-realistic voices.
    Install: pip install elevenlabs
    Requires API key.
    """

    def __init__(self, api_key: str, voice_id: str = "21m00Tcm4TlvDq8ikWAM"):
        from elevenlabs.client import ElevenLabs
        self._client = ElevenLabs(api_key=api_key)
        self._voice_id = voice_id
        logger.info("✅  ElevenLabs TTS ready")

    def synthesize(self, text: str, language: str) -> TTSResult:
        import io
        from pydub import AudioSegment

        t0 = time.time()
        audio_stream = self._client.generate(
            text=text,
            voice=self._voice_id,
            model="eleven_multilingual_v2",
            output_format="mp3_44100_128",
        )
        buf = io.BytesIO(b"".join(audio_stream))
        seg = AudioSegment.from_mp3(buf).set_frame_rate(22050).set_channels(1)
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32) / 32768.0

        return TTSResult(
            audio=samples,
            sample_rate=22050,
            latency_ms=(time.time() - t0) * 1000,
            text=text,
        )


# ─────────────────────── Amazon Polly ──────────────────────────────

class AmazonPollyTTS(BaseTTS):
    """
    Amazon Polly — good quality, many language/voice options.
    Install: pip install boto3 pydub
    """

    VOICE_MAP = {
        "en": "Joanna", "es": "Lucia", "fr": "Léa", "de": "Marlene",
        "it": "Bianca", "pt": "Inês", "ru": "Tatyana", "ja": "Mizuki",
        "ko": "Seoyeon", "zh": "Zhiyu", "ar": "Zeina", "nl": "Lotte",
        "pl": "Ewa", "tr": "Filiz", "sv": "Astrid", "da": "Naja",
        "fi": "Suvi", "nb": "Liv", "ro": "Carmen",
    }

    def __init__(self, region: str = "us-east-1", voice_id: Optional[str] = None):
        import boto3
        self._client = boto3.client("polly", region_name=region)
        self._default_voice = voice_id
        logger.info("✅  Amazon Polly TTS ready")

    def synthesize(self, text: str, language: str) -> TTSResult:
        from pydub import AudioSegment
        import io

        t0 = time.time()
        voice = self._default_voice or self.VOICE_MAP.get(language, "Joanna")
        response = self._client.synthesize_speech(
            Text=text, OutputFormat="mp3", VoiceId=voice,
            Engine="neural" if voice in ["Joanna", "Matthew", "Aria"] else "standard",
        )
        buf = io.BytesIO(response["AudioStream"].read())
        seg = AudioSegment.from_mp3(buf).set_frame_rate(22050).set_channels(1)
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32) / 32768.0

        return TTSResult(
            audio=samples,
            sample_rate=22050,
            latency_ms=(time.time() - t0) * 1000,
            text=text,
        )


# ─────────────────────── Factory ───────────────────────────────────

class TTSEngine:
    """
    Unified TTS interface.

    Usage:
        engine = TTSEngine(backend="coqui")
        result = await engine.synthesize_async("Hello world", language="en")
    """

    def __init__(self, backend: str = "gtts", **kwargs):
        if backend == "coqui":
            self._tts = CoquiTTS(
                model_name=kwargs.get("coqui_model", "tts_models/multilingual/multi-dataset/xtts_v2"),
                speaker=kwargs.get("coqui_speaker"),
                device=kwargs.get("device", "cpu"),
                speed=kwargs.get("speed", 1.0),
            )
        elif backend == "gtts":
            self._tts = GTTSSynthesizer()
        elif backend == "elevenlabs":
            self._tts = ElevenLabsTTS(
                api_key=kwargs["elevenlabs_api_key"],
                voice_id=kwargs.get("elevenlabs_voice_id", "21m00Tcm4TlvDq8ikWAM"),
            )
        elif backend == "polly":
            self._tts = AmazonPollyTTS(
                region=kwargs.get("polly_region", "us-east-1"),
                voice_id=kwargs.get("polly_voice_id"),
            )
        else:
            raise ValueError(f"Unknown TTS backend: {backend}")

    async def synthesize_async(self, text: str, language: str = "en") -> TTSResult:
        text = text.strip()
        if not text:
            return TTSResult(audio=np.array([], dtype=np.float32), sample_rate=22050, latency_ms=0, text="")
        # Reject text that is mostly dots/punctuation (bad ASR output)
        non_punct = sum(1 for c in text if c.isalpha())
        if non_punct < 3:
            return TTSResult(audio=np.array([], dtype=np.float32), sample_rate=22050, latency_ms=0, text="")
        return await self._tts.synthesize_async(text, language)
