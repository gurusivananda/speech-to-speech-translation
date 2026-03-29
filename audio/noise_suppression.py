"""
audio/noise_suppression.py
--------------------------
Pluggable noise suppression layer.

Backends:
  1. RNNoise  – optional (Linux-friendly)
  2. noisereduce – Python fallback (Windows-safe)
  3. passthrough – no noise reduction

This version automatically falls back if rnnoise is unavailable.
"""

from __future__ import annotations
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

RNNOISE_SR = 48000
RNNOISE_FRAME = 480


# ─────────────────────────────────────────
# RNNoise (optional)
# ─────────────────────────────────────────

class RNNoiseSupressor:
    def __init__(self):
        try:
            import rnnoise

            self._denoiser = rnnoise.RNNoise()
            self._buffer = np.array([], dtype=np.float32)

            logger.info("✅ RNNoise loaded")

            self.available = True

        except ImportError:
            logger.warning(
                "⚠️ RNNoise not available — falling back to noisereduce"
            )

            self.available = False
            self._denoiser = None
            self._buffer = np.array([], dtype=np.float32)

    def process(self, audio: np.ndarray, source_sr: int) -> np.ndarray:
        if not self.available:
            return audio

        import librosa

        audio_48k = librosa.resample(
            audio,
            orig_sr=source_sr,
            target_sr=RNNOISE_SR,
        )

        self._buffer = np.concatenate([self._buffer, audio_48k])

        cleaned_frames = []

        while len(self._buffer) >= RNNOISE_FRAME:

            frame = self._buffer[:RNNOISE_FRAME]
            self._buffer = self._buffer[RNNOISE_FRAME:]

            frame_int16 = (frame * 32767).astype(np.int16)

            cleaned_int16 = self._denoiser.process_frame(
                frame_int16
            )

            cleaned_frames.append(
                cleaned_int16.astype(np.float32) / 32767.0
            )

        if not cleaned_frames:
            return audio

        cleaned_48k = np.concatenate(cleaned_frames)

        cleaned = librosa.resample(
            cleaned_48k,
            orig_sr=RNNOISE_SR,
            target_sr=source_sr,
        )

        return cleaned.astype(np.float32)


# ─────────────────────────────────────────
# noisereduce (fallback — recommended)
# ─────────────────────────────────────────

class NoiseReduceSupressor:
    def __init__(self, stationary: bool = True):

        try:
            import noisereduce

            logger.info("✅ noisereduce loaded")

        except ImportError:

            logger.warning(
                "⚠️ noisereduce not installed — fallback passthrough"
            )

        self._stationary = stationary
        self._noise_profile: Optional[np.ndarray] = None

    def process(self, audio: np.ndarray, source_sr: int):

        try:
            import noisereduce as nr

            cleaned = nr.reduce_noise(
                y=audio,
                sr=source_sr,
                stationary=self._stationary,
                prop_decrease=0.75,
            )

            return cleaned.astype(np.float32)

        except Exception as e:

            logger.warning(
                f"NoiseReduce failed: {e}"
            )

            return audio


# ─────────────────────────────────────────
# Passthrough
# ─────────────────────────────────────────

class PassthroughSupressor:
    def process(self, audio: np.ndarray, source_sr: int):

        return audio


# ─────────────────────────────────────────
# Main Factory
# ─────────────────────────────────────────

class NoiseSuppressor:

    def __init__(
        self,
        backend: str = "rnnoise",
        enabled: bool = True,
        **kwargs,
    ):

        self.enabled = enabled

        if not enabled:

            logger.info("Noise suppression disabled")

            self._impl = PassthroughSupressor()

            return

        # Try RNNoise first
        if backend == "rnnoise":

            rn = RNNoiseSupressor()

            if rn.available:

                self._impl = rn

            else:

                logger.info(
                    "Using noisereduce fallback"
                )

                self._impl = NoiseReduceSupressor(
                    **kwargs
                )

        elif backend == "noisereduce":

            self._impl = NoiseReduceSupressor(
                **kwargs
            )

        elif backend == "none":

            self._impl = PassthroughSupressor()

        else:

            raise ValueError(
                f"Unknown noise backend: {backend}"
            )

    def process(
        self,
        audio: np.ndarray,
        sr: int,
    ) -> np.ndarray:

        if not self.enabled:

            return audio

        if len(audio) == 0:

            return audio

        try:

            result = self._impl.process(
                audio,
                sr,
            )

            return np.clip(
                result,
                -1.0,
                1.0,
            )

        except Exception as e:

            logger.warning(
                f"Noise suppression failed: {e}"
            )

            return audio