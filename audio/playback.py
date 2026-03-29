"""
audio/playback.py
-----------------
Plays synthesised audio to the system speaker.

Uses sounddevice for low-latency output.
Supports:
  - Direct play (blocking/non-blocking)
  - Queue-based async playback
  - Volume control
  - Sample rate conversion
"""

from __future__ import annotations
import asyncio
import logging
import queue
import threading
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class AudioPlayer:
    """
    Plays audio chunks to the speaker.
    Queues chunks and plays them in a background thread to avoid blocking.
    """

    def __init__(self, sample_rate: int = 22050, device_index: Optional[int] = None, volume: float = 1.0):
        self.sample_rate = sample_rate
        self.device_index = device_index
        self.volume = volume
        self._q: queue.Queue = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._playing = threading.Event()

    def start(self):
        """Start the background playback thread."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._playback_loop, daemon=True)
        self._thread.start()
        logger.info("🔊  Audio player started")

    def stop(self):
        """Stop playback and drain queue."""
        self._stop.set()
        self._q.put(None)  # Sentinel
        if self._thread:
            self._thread.join(timeout=2)
        logger.info("🔊  Audio player stopped")

    def play(self, audio: np.ndarray, sample_rate: int):
        """Queue audio for playback (non-blocking)."""
        if len(audio) == 0:
            return
        self._q.put((audio * self.volume, sample_rate))

    async def play_async(self, audio: np.ndarray, sample_rate: int):
        """Async-friendly play — schedules and returns immediately."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.play, audio, sample_rate)

    def is_playing(self) -> bool:
        return self._playing.is_set()

    def _playback_loop(self):
        import sounddevice as sd
        import librosa

        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.1)
                if item is None:
                    break

                audio, sr = item
                self._playing.set()

                # Resample if needed
                if sr != self.sample_rate:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)

                # Ensure float32 and clipped
                audio = np.clip(audio.astype(np.float32), -1.0, 1.0)

                sd.play(audio, samplerate=self.sample_rate, device=self.device_index, blocking=True)
                self._playing.clear()

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Playback error: {e}")
                self._playing.clear()


def save_audio(audio: np.ndarray, sample_rate: int, path: str):
    """Save audio to a WAV file."""
    import soundfile as sf
    sf.write(path, audio, sample_rate)
    logger.info(f"💾  Audio saved to {path}")


def play_blocking(audio: np.ndarray, sample_rate: int):
    """Play audio synchronously (blocks until done)."""
    import sounddevice as sd
    sd.play(audio.astype(np.float32), samplerate=sample_rate, blocking=True)
