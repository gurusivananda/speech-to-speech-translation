"""
asr/language_id.py
------------------
Language Identification (LID) — detects spoken language.

Fixed for faster-whisper compatibility.
Uses transcribe() instead of detect_language().
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Language names
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
}


@dataclass
class LIDResult:
    language: str
    language_name: str
    confidence: float
    all_probs: dict | None = None


class WhisperLID:
    """
    Faster-Whisper based language detection.
    """

    def __init__(
        self,
        model_size: str = "tiny",
        device: str = "cpu",
        models_dir: str = "models",
    ):
        from faster_whisper import WhisperModel

        logger.info(f"Loading Whisper-LID ({model_size})...")

        self._model = WhisperModel(
            model_size,
            device=device,
            compute_type="int8",
            download_root=models_dir,
        )

        logger.info("✅ Whisper LID ready")

    def detect(self, audio: np.ndarray, sr: int) -> LIDResult:
        import librosa

        # Resample to 16kHz
        if sr != 16000:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=16000,
            )

        audio = audio.astype(np.float32)

        try:
            segments, info = self._model.transcribe(
                audio,
                beam_size=1,
                language=None,
                task="transcribe",
            )

            lang = info.language or "en"
            confidence = info.language_probability or 0.5

        except Exception as e:
            logger.warning(f"LID failed: {e}")
            lang = "en"
            confidence = 0.5

        return LIDResult(
            language=lang,
            language_name=LANGUAGE_NAMES.get(lang, lang),
            confidence=float(confidence),
            all_probs={lang: confidence},
        )


class TextLID:
    """
    Text-based fallback using langdetect.
    """

    def __init__(self):
        try:
            import langdetect  # noqa
            logger.info("✅ langdetect ready")
        except ImportError:
            raise RuntimeError(
                "langdetect not installed. pip install langdetect"
            )

    def detect_from_text(self, text: str) -> LIDResult:
        from langdetect import detect, detect_langs

        langs = detect_langs(text)

        top = langs[0]

        return LIDResult(
            language=top.lang,
            language_name=LANGUAGE_NAMES.get(top.lang, top.lang),
            confidence=top.prob,
            all_probs={l.lang: l.prob for l in langs},
        )


class LanguageIdentifier:
    """
    Combined language detection system.
    """

    def __init__(
        self,
        backend: str = "whisper",
        whisper_model: str = "tiny",
        device: str = "cpu",
        confidence_threshold: float = 0.75,
        models_dir: str = "models",
        cache_size: int = 3,
    ):

        self.confidence_threshold = confidence_threshold

        self._cache: list[str] = []
        self._cache_size = cache_size

        if backend == "whisper":
            self._audio_lid = WhisperLID(
                whisper_model,
                device,
                models_dir,
            )
        else:
            self._audio_lid = None

        self._text_lid = None

    def detect_from_audio(
        self,
        audio: np.ndarray,
        sr: int,
    ) -> LIDResult:

        if self._audio_lid:

            result = self._audio_lid.detect(
                audio,
                sr,
            )

            self._update_cache(result.language)

            return result

        lang = self._most_common_cached() or "en"

        return LIDResult(
            language=lang,
            language_name=LANGUAGE_NAMES.get(lang, lang),
            confidence=0.5,
        )

    def detect_from_text(
        self,
        text: str,
        audio_result: Optional[LIDResult] = None,
    ) -> LIDResult:

        if (
            audio_result
            and audio_result.confidence
            >= self.confidence_threshold
        ):
            return audio_result

        if not self._text_lid:
            self._text_lid = TextLID()

        try:

            result = self._text_lid.detect_from_text(text)

            self._update_cache(result.language)

            return result

        except Exception:

            return audio_result or LIDResult(
                language="en",
                language_name="English",
                confidence=0.3,
            )

    def _update_cache(self, lang: str):

        self._cache.append(lang)

        if len(self._cache) > self._cache_size:
            self._cache.pop(0)

    def _most_common_cached(self) -> Optional[str]:

        if not self._cache:
            return None

        return max(
            set(self._cache),
            key=self._cache.count,
        )

    @staticmethod
    def get_language_name(code: str) -> str:

        return LANGUAGE_NAMES.get(code, code)