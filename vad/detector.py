"""
vad/detector.py
---------------
Voice Activity Detection — determines when the user is speaking.

Backends:
  1. Silero VAD  – SOTA neural VAD, runs on torch, ~1ms latency per 30ms chunk
  2. WebRTC VAD  – Classic C-based VAD, ultra-fast, slightly less accurate

Pipeline:
  audio chunks → VAD → [SPEECH / SILENCE] events
  When speech ends → emit full utterance buffer for ASR

State machine:
  SILENCE → (speech detected) → SPEAKING → (silence > threshold) → END_OF_UTTERANCE
"""

from __future__ import annotations
import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import AsyncIterator, Optional

import numpy as np

logger = logging.getLogger(__name__)


class VADState(Enum):
    SILENCE = auto()
    SPEAKING = auto()


@dataclass
class Utterance:
    """A complete speech segment ready for ASR."""
    audio: np.ndarray          # float32 PCM at target SR
    sample_rate: int
    start_time: float
    end_time: float
    duration_ms: float = field(init=False)

    def __post_init__(self):
        self.duration_ms = (self.end_time - self.start_time) * 1000


# ─────────────────────── Silero VAD ────────────────────────────────

class SileroVAD:
    """
    Uses silero-vad from torch.hub.
    Model: ~1.8MB, inference: ~1ms per 30ms chunk on CPU.
    """

    SILERO_SR = 16000  # Model requires 16kHz
    CHUNK_SAMPLES = {8000: 256, 16000: 512}  # Required chunk sizes

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._model = None
        self._utils = None
        self._chunk_size = self.CHUNK_SAMPLES[self.SILERO_SR]

    def load(self):
        import torch
        logger.info("Loading Silero VAD model...")
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
        )
        self._model = model
        self._utils = utils
        logger.info("✅  Silero VAD ready")

    def is_speech(self, audio: np.ndarray, sr: int) -> float:
        """Returns speech probability [0, 1]."""
        import torch
        import librosa

        if sr != self.SILERO_SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.SILERO_SR)

        # Ensure correct chunk size
        if len(audio) < self._chunk_size:
            audio = np.pad(audio, (0, self._chunk_size - len(audio)))
        audio = audio[: self._chunk_size]

        tensor = torch.from_numpy(audio).unsqueeze(0)
        with torch.no_grad():
            prob = self._model(tensor, self.SILERO_SR).item()
        return float(prob)


# ─────────────────────── WebRTC VAD ────────────────────────────────

class WebRTCVAD:
    """
    Uses py-webrtcvad.
    Ultra-fast (~0.1ms/frame), int16 input, fixed frame sizes.
    """

    VALID_RATES = {8000, 16000, 32000, 48000}
    VALID_FRAMES_MS = {10, 20, 30}

    def __init__(self, aggressiveness: int = 2):
        try:
            import webrtcvad
            self._vad = webrtcvad.Vad(aggressiveness)
            logger.info(f"✅  WebRTC VAD ready (aggressiveness={aggressiveness})")
        except ImportError:
            raise RuntimeError("webrtcvad not installed. pip install webrtcvad-wheels")

    def is_speech(self, audio: np.ndarray, sr: int, frame_ms: int = 30) -> float:
        """Returns 1.0 (speech) or 0.0 (silence)."""
        import librosa

        if sr not in self.VALID_RATES:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000

        # WebRTC needs int16 bytes
        num_samples = int(sr * frame_ms / 1000)
        if len(audio) < num_samples:
            audio = np.pad(audio, (0, num_samples - len(audio)))
        frame = audio[:num_samples]
        frame_int16 = (frame * 32767).astype(np.int16)
        result = self._vad.is_speech(frame_int16.tobytes(), sr)
        return 1.0 if result else 0.0


# ─────────────────── VAD State Machine ─────────────────────────────

class VADProcessor:
    """
    Wraps a VAD backend with a state machine that:
    1. Accumulates audio during speech
    2. Emits Utterance when speech ends (after silence_ms of quiet)
    3. Includes pre-roll buffer to capture speech onset
    """

    def __init__(
        self,
        backend: str = "silero",
        sample_rate: int = 16000,
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 700,
        webrtc_aggressiveness: int = 2,
        pre_roll_ms: int = 150,  # Audio to prepend before speech onset
    ):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_speech_frames = int(min_speech_ms / 30)
        self.min_silence_frames = int(min_silence_ms / 30)
        self.pre_roll_frames = int(pre_roll_ms / 30)

        # Init backend
        if backend == "silero":
            self._detector = SileroVAD(threshold=threshold)
            self._detector.load()
        elif backend == "webrtc":
            self._detector = WebRTCVAD(aggressiveness=webrtc_aggressiveness)
        else:
            raise ValueError(f"Unknown VAD backend: {backend}")

        # State
        self._state = VADState.SILENCE
        self._speech_frames = 0
        self._silence_frames = 0
        self._speech_buffer: list[np.ndarray] = []
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        self._utterance_start: float = 0.0

    async def process_chunks(
        self, chunk_iter: AsyncIterator[np.ndarray]
    ) -> AsyncIterator[Utterance]:
        """
        Async generator: consumes audio chunks, yields complete Utterances.
        """
        async for chunk in chunk_iter:
            utterance = self._process_chunk(chunk)
            if utterance is not None:
                yield utterance

    def _process_chunk(self, chunk: np.ndarray) -> Optional[Utterance]:
        """Process one audio chunk through the VAD state machine."""
        prob = self._detector.is_speech(chunk, self.sample_rate)
        is_speech = prob >= self.threshold

        if self._state == VADState.SILENCE:
            self._pre_roll.append(chunk)
            if is_speech:
                self._speech_frames += 1
                if self._speech_frames >= self.min_speech_frames:
                    # Transition to SPEAKING
                    self._state = VADState.SPEAKING
                    self._utterance_start = time.time()
                    # Prepend pre-roll
                    self._speech_buffer = list(self._pre_roll)
                    self._speech_buffer.append(chunk)
                    self._silence_frames = 0
                    logger.debug("🔊  Speech START")
            else:
                self._speech_frames = 0

        elif self._state == VADState.SPEAKING:
            self._speech_buffer.append(chunk)
            if not is_speech:
                self._silence_frames += 1
                if self._silence_frames >= self.min_silence_frames:
                    # Transition to SILENCE → emit utterance
                    self._state = VADState.SILENCE
                    self._speech_frames = 0
                    self._silence_frames = 0
                    audio = np.concatenate(self._speech_buffer)
                    self._speech_buffer = []
                    utterance = Utterance(
                        audio=audio,
                        sample_rate=self.sample_rate,
                        start_time=self._utterance_start,
                        end_time=time.time(),
                    )
                    logger.debug(f"🔇  Speech END — {utterance.duration_ms:.0f}ms")
                    return utterance
            else:
                self._silence_frames = 0

        return None

    def reset(self):
        """Reset state machine (e.g., on stream restart)."""
        self._state = VADState.SILENCE
        self._speech_frames = 0
        self._silence_frames = 0
        self._speech_buffer = []
        self._pre_roll.clear()
