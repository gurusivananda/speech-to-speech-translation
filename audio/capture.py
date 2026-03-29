"""
audio/capture.py
----------------
Low-latency microphone capture using PyAudio / sounddevice.
Streams raw PCM audio into an asyncio queue as numpy arrays.

Design decisions:
  - sounddevice preferred over PyAudio (pure C, less overhead)
  - Non-blocking callback writes into a thread-safe queue
  - Configurable chunk size (default 30ms → matches Silero VAD requirement)
"""

from __future__ import annotations
import asyncio
import logging
import queue
import threading
import numpy as np
from typing import Optional, AsyncIterator, Callable

logger = logging.getLogger(__name__)


class MicrophoneStream:
    """
    Captures audio from the default (or specified) microphone.

    Usage:
        stream = MicrophoneStream(sample_rate=16000, chunk_ms=30)
        async with stream:
            async for chunk in stream.audio_chunks():
                process(chunk)  # chunk: np.ndarray, shape (N,), float32 [-1, 1]
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_ms: int = 30,
        device_index: Optional[int] = None,
        queue_maxsize: int = 100,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_frames = int(sample_rate * chunk_ms / 1000)
        self.device_index = device_index
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_maxsize)
        self._stream = None
        self._stop_event = threading.Event()
        self._overflow_count = 0

    # ── Lifecycle ──────────────────────────────────────────────────

    async def __aenter__(self):
        self.start()
        return self

    async def __aexit__(self, *_):
        self.stop()

    def start(self):
        """Open the audio device and start streaming."""
        try:
            import sounddevice as sd
        except ImportError:
            raise RuntimeError("sounddevice not installed. Run: pip install sounddevice")

        self._stop_event.clear()
        logger.info(
            f"🎤  Opening mic: sr={self.sample_rate}Hz, "
            f"chunk={self.chunk_frames}frames ({self.chunk_frames/self.sample_rate*1000:.0f}ms)"
        )

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.chunk_frames,
            device=self.device_index,
            callback=self._sd_callback,
            latency="low",
        )
        self._stream.start()

    def stop(self):
        """Stop and close the audio stream."""
        self._stop_event.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info(f"🎤  Mic closed. Overflows: {self._overflow_count}")

    # ── Callback (runs in sounddevice's audio thread) ──────────────

    def _sd_callback(self, indata: np.ndarray, frames: int, time_info, status):
        """Called by sounddevice for every chunk."""
        if status:
            logger.debug(f"Audio status: {status}")
        if self._stop_event.is_set():
            return

        mono = indata[:, 0] if indata.ndim > 1 else indata.copy()
        try:
            self._q.put_nowait(mono.copy())
        except queue.Full:
            self._overflow_count += 1
            if self._overflow_count % 10 == 1:
                logger.warning(f"⚠️  Audio queue full ({self._overflow_count} drops)")

    # ── Async iterator ─────────────────────────────────────────────

    async def audio_chunks(self, timeout: float = 0.1) -> AsyncIterator[np.ndarray]:
        """
        Yields audio chunks as numpy float32 arrays.
        Shape: (chunk_frames,) — mono, normalised to [-1, 1].
        """
        loop = asyncio.get_event_loop()
        while not self._stop_event.is_set():
            try:
                chunk = await loop.run_in_executor(
                    None, lambda: self._q.get(timeout=timeout)
                )
                yield chunk
            except queue.Empty:
                continue


class AudioFileStream:
    """
    Simulates real-time streaming from a WAV/MP3 file.
    Useful for testing without a physical microphone.
    """

    def __init__(self, file_path: str, target_sr: int = 16000, chunk_ms: int = 30):
        self.file_path = file_path
        self.target_sr = target_sr
        self.chunk_frames = int(target_sr * chunk_ms / 1000)

    async def audio_chunks(self) -> AsyncIterator[np.ndarray]:
        import librosa
        audio, sr = librosa.load(self.file_path, sr=self.target_sr, mono=True)
        total = len(audio)
        i = 0
        real_time_delay = self.chunk_frames / self.target_sr

        while i < total:
            chunk = audio[i : i + self.chunk_frames]
            if len(chunk) < self.chunk_frames:
                chunk = np.pad(chunk, (0, self.chunk_frames - len(chunk)))
            yield chunk
            i += self.chunk_frames
            await asyncio.sleep(real_time_delay)  # simulate real-time


def list_audio_devices() -> list[dict]:
    """List all available audio input devices."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        return [
            {"index": i, "name": d["name"], "channels": d["max_input_channels"]}
            for i, d in enumerate(devices)
            if d["max_input_channels"] > 0
        ]
    except ImportError:
        return []
