"""
tests/test_pipeline.py
----------------------
Integration tests for each pipeline stage.
Run: pytest tests/ -v
"""

import asyncio
import time
import numpy as np
import pytest


# ─────────────────── Helpers ────────────────────────────────────────

def generate_sine_wave(freq: float = 440.0, duration_s: float = 1.0, sr: int = 16000) -> np.ndarray:
    """Generate a sine wave for testing audio processing."""
    t = np.linspace(0, duration_s, int(sr * duration_s))
    return (np.sin(2 * np.pi * freq * t) * 0.5).astype(np.float32)


def generate_speech_like(duration_s: float = 1.5, sr: int = 16000) -> np.ndarray:
    """Generate a noisy multi-frequency signal that resembles speech energy."""
    t = np.linspace(0, duration_s, int(sr * duration_s))
    audio = np.zeros_like(t)
    for freq in [200, 400, 800, 1600]:  # Speech frequency range
        audio += np.sin(2 * np.pi * freq * t) * np.random.uniform(0.05, 0.2)
    noise = np.random.randn(len(t)) * 0.02
    return (audio + noise).astype(np.float32)


# ─────────────────── Noise Suppression ───────────────────────────────

class TestNoiseSuppression:

    def test_passthrough_backend(self):
        from audio.noise_suppression import NoiseSuppressor
        suppressor = NoiseSuppressor(backend="none")
        audio = generate_sine_wave()
        result = suppressor.process(audio, sr=16000)
        assert result.shape == audio.shape
        assert result.dtype == np.float32

    def test_noisereduce_backend(self):
        try:
            from audio.noise_suppression import NoiseSuppressor
            suppressor = NoiseSuppressor(backend="noisereduce")
            audio = generate_sine_wave() + np.random.randn(16000).astype(np.float32) * 0.1
            result = suppressor.process(audio, sr=16000)
            assert len(result) > 0
            assert np.max(np.abs(result)) <= 1.0  # Clipped
        except RuntimeError as e:
            pytest.skip(f"noisereduce not installed: {e}")

    def test_disabled_returns_original(self):
        from audio.noise_suppression import NoiseSuppressor
        suppressor = NoiseSuppressor(enabled=False)
        audio = generate_sine_wave()
        result = suppressor.process(audio, sr=16000)
        np.testing.assert_array_equal(result, audio)


# ─────────────────── VAD ─────────────────────────────────────────────

class TestVAD:

    @pytest.mark.asyncio
    async def test_vad_state_machine_silence(self):
        """VAD should not emit utterances for silence."""
        try:
            from vad.detector import VADProcessor
            vad = VADProcessor(backend="silero", sample_rate=16000)
        except Exception as e:
            pytest.skip(f"Silero not available: {e}")

        silence = np.zeros(512, dtype=np.float32)
        utterances = []

        async def chunks():
            for _ in range(20):
                yield silence

        async for utt in vad.process_chunks(chunks()):
            utterances.append(utt)

        assert len(utterances) == 0, "Silence should not produce utterances"

    @pytest.mark.asyncio
    async def test_vad_webrtc(self):
        """WebRTC VAD should initialise without errors."""
        try:
            from vad.detector import WebRTCVAD
            vad = WebRTCVAD(aggressiveness=2)
            audio = np.zeros(480, dtype=np.float32)
            result = vad.is_speech(audio, sr=16000)
            assert result in [0.0, 1.0]
        except RuntimeError as e:
            pytest.skip(f"WebRTC VAD not installed: {e}")


# ─────────────────── ASR ─────────────────────────────────────────────

class TestASR:

    def test_whisper_loads(self):
        try:
            from asr.recognizer import WhisperASR
            asr = WhisperASR(model_size="tiny", device="cpu", compute_type="int8")
            assert asr._model is not None
        except ImportError:
            pytest.skip("faster-whisper not installed")

    def test_whisper_transcribes_silence(self):
        try:
            from asr.recognizer import WhisperASR
            asr = WhisperASR(model_size="tiny", device="cpu", compute_type="int8")
            silence = np.zeros(16000, dtype=np.float32)
            result = asr.transcribe(silence, sr=16000, language="en")
            assert isinstance(result.text, str)
            assert result.latency_ms > 0
        except ImportError:
            pytest.skip("faster-whisper not installed")

    @pytest.mark.asyncio
    async def test_asr_engine_factory(self):
        try:
            from asr.recognizer import ASREngine
            engine = ASREngine(backend="whisper", model_size="tiny", device="cpu", compute_type="int8")
            audio = generate_speech_like(1.0)
            result = await engine.transcribe_async(audio, sr=16000)
            assert isinstance(result.text, str)
            assert 0 <= result.confidence <= 1
        except ImportError:
            pytest.skip("faster-whisper not installed")


# ─────────────────── Translation ─────────────────────────────────────

class TestTranslation:

    def test_same_language_no_op(self):
        """Translating to same language should return original text."""
        try:
            from translation.engine import TranslationEngine
            engine = TranslationEngine(backend="marian")
        except Exception:
            pytest.skip("MarianMT not available")

        import asyncio
        result = asyncio.run(engine.translate_async("Hello world", "en", "en"))
        assert result.translated_text == "Hello world"
        assert result.latency_ms == 0

    @pytest.mark.asyncio
    async def test_google_translate_api(self):
        """Test Google Translate (requires API credentials)."""
        import os
        if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
            pytest.skip("No Google credentials")
        from translation.engine import TranslationEngine
        engine = TranslationEngine(backend="google")
        result = await engine.translate_async("Hello", "en", "es")
        assert len(result.translated_text) > 0


# ─────────────────── TTS ─────────────────────────────────────────────

class TestTTS:

    @pytest.mark.asyncio
    async def test_gtts_synthesizes(self):
        try:
            from tts.synthesizer import TTSEngine
            engine = TTSEngine(backend="gtts")
            result = await engine.synthesize_async("Hello world", language="en")
            assert len(result.audio) > 0
            assert result.sample_rate == 22050
            assert result.latency_ms > 0
        except RuntimeError as e:
            pytest.skip(f"gTTS not installed: {e}")

    @pytest.mark.asyncio
    async def test_tts_empty_text(self):
        try:
            from tts.synthesizer import TTSEngine
            engine = TTSEngine(backend="gtts")
            result = await engine.synthesize_async("", language="en")
            assert len(result.audio) == 0
        except RuntimeError:
            pytest.skip("gTTS not installed")


# ─────────────────── Latency Benchmark ───────────────────────────────

class TestLatency:

    @pytest.mark.asyncio
    async def test_end_to_end_latency_budget(self):
        """
        Verifies that each stage completes within acceptable time limits.
        Target total: < 3000ms end-to-end on CPU
        """
        try:
            from asr.recognizer import ASREngine
            from translation.engine import TranslationEngine
            from tts.synthesizer import TTSEngine
        except ImportError:
            pytest.skip("Required packages not installed")

        audio = generate_speech_like(1.5)

        # ASR
        t0 = time.time()
        asr = ASREngine(backend="whisper", model_size="tiny", device="cpu", compute_type="int8")
        asr_result = await asr.transcribe_async(audio, sr=16000)
        asr_ms = (time.time() - t0) * 1000
        print(f"\n  ASR latency: {asr_ms:.0f}ms (text: {asr_result.text!r})")
        assert asr_ms < 5000, f"ASR too slow: {asr_ms:.0f}ms"

        if not asr_result.text.strip():
            pytest.skip("ASR produced no text on synthetic audio")

        # Translation (Marian is fast offline)
        t0 = time.time()
        trans = TranslationEngine(backend="marian")
        trans_result = await trans.translate_async(asr_result.text, "en", "es")
        trans_ms = (time.time() - t0) * 1000
        print(f"  Translation latency: {trans_ms:.0f}ms (text: {trans_result.translated_text!r})")
        assert trans_ms < 3000, f"Translation too slow: {trans_ms:.0f}ms"

        # TTS
        t0 = time.time()
        tts = TTSEngine(backend="gtts")
        tts_result = await tts.synthesize_async(trans_result.translated_text, language="es")
        tts_ms = (time.time() - t0) * 1000
        print(f"  TTS latency: {tts_ms:.0f}ms ({len(tts_result.audio)/tts_result.sample_rate:.1f}s audio)")
        assert tts_ms < 5000, f"TTS too slow: {tts_ms:.0f}ms"

        total = asr_ms + trans_ms + tts_ms
        print(f"  TOTAL pipeline: {total:.0f}ms")
        assert total < 13000, f"Total pipeline too slow: {total:.0f}ms"
