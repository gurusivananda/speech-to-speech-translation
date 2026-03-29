"""
config/settings.py
CPU-friendly configuration
Optimized to avoid 5GB Seamless downloads
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import yaml
import dataclasses


# ─────────────────────────── Audio ────────────────────────────

@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    chunk_ms: int = 30
    device_index: Optional[int] = None


# ─────────────────────────── Noise ────────────────────────────

@dataclass
class NoiseConfig:
    enabled: bool = True

    # RNNoise fails on Windows → use fallback
    backend: str = "noisereduce"

    rnnoise_model_path: Optional[str] = None


# ─────────────────────────── VAD ────────────────────────────

@dataclass
class VADConfig:
    backend: str = "silero"
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 700
    webrtc_aggressiveness: int = 2


# ─────────────────────────── LID ────────────────────────────

@dataclass
class LIDConfig:
    backend: str = "whisper"

    # fastest option
    whisper_model: str = "tiny"

    confidence_threshold: float = 0.75


# ─────────────────────────── ASR ────────────────────────────

@dataclass
class ASRConfig:
    backend: str = "whisper"

    # CPU friendly
    whisper_model: str = "tiny"

    # IMPORTANT: CPU mode
    whisper_device: str = "cpu"

    whisper_compute_type: str = "int8"

    google_api_key: Optional[str] = None
    azure_key: Optional[str] = None
    azure_region: Optional[str] = None

    nemo_model: str = "stt_en_conformer_ctc_large"

    beam_size: int = 3

    language: Optional[str] = None


# ─────────────────────────── Translation ────────────────────────────

@dataclass
class TranslationConfig:
    """
    FIXED: Uses Marian instead of Seamless
    Prevents 5GB model download
    """

    # 🔴 CRITICAL FIX
    backend: str = "marian"

    # Lightweight translation (~300MB)
    marian_model_dir: str = "Helsinki-NLP/opus-mt-en-hi"

    # Disable Seamless completely
    seamless_model: str = ""

    google_api_key: Optional[str] = None
    azure_key: Optional[str] = None
    azure_region: Optional[str] = None

    # English → Hindi
    target_language: str = "hi"

    source_language: Optional[str] = None


# ─────────────────────────── TTS ────────────────────────────

@dataclass
class TTSConfig:

    # Lightweight fallback
    backend: str = "gtts"

    coqui_model: str = ""
    coqui_speaker: Optional[str] = None

    elevenlabs_api_key: Optional[str] = None
    elevenlabs_voice_id: str = ""

    polly_region: str = "us-east-1"
    polly_voice_id: str = "Joanna"

    sample_rate: int = 22050

    speed: float = 1.0


# ─────────────────────────── Server ────────────────────────────

@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000

    cors_origins: list = field(default_factory=lambda: ["*"])

    ws_path: str = "/ws/translate"


# ─────────────────────────── Root ────────────────────────────

@dataclass
class Settings:
    audio: AudioConfig = field(default_factory=AudioConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    lid: LIDConfig = field(default_factory=LIDConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    log_level: str = "INFO"

    models_dir: str = "models"

    output_dir: str = "output"

    @classmethod
    def from_yaml(cls, path: str = "config/config.yaml"):

        p = Path(path)

        raw: dict = {}

        if p.exists():
            with open(p) as f:
                raw = yaml.safe_load(f) or {}

        def _load(dc_cls, key):

            sub = raw.get(key, {}) or {}

            prefix = key.upper() + "__"

            for k, v in os.environ.items():
                if k.startswith(prefix):
                    sub[k[len(prefix):].lower()] = v

            obj = dc_cls.__new__(dc_cls)

            defaults = {
                f.name: f.default if f.default is not dataclasses.MISSING
                else f.default_factory()
                for f in dataclasses.fields(dc_cls)
                if not (
                    f.default is dataclasses.MISSING
                    and f.default_factory is dataclasses.MISSING
                )
            }

            merged = {**defaults, **sub}

            obj.__init__(
                **{
                    k: v
                    for k, v in merged.items()
                    if k in {f.name for f in dataclasses.fields(dc_cls)}
                }
            )

            return obj

        return cls(
            audio=_load(AudioConfig, "audio"),
            noise=_load(NoiseConfig, "noise"),
            vad=_load(VADConfig, "vad"),
            lid=_load(LIDConfig, "lid"),
            asr=_load(ASRConfig, "asr"),
            translation=_load(TranslationConfig, "translation"),
            tts=_load(TTSConfig, "tts"),
            server=_load(ServerConfig, "server"),
        )