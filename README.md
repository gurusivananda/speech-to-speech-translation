# 🌐 VoiceBridge — Real-Time Speech-to-Speech Translation

**End-to-end pipeline: Mic → Noise Suppression → VAD → LID → ASR → Translation → TTS → Speaker**

---

## Quick Start

```bash
pip install -r requirements.txt
python main.py --mode full
# Open http://localhost:8000
```

## Pipeline

```
Microphone → RNNoise → Silero VAD → Whisper LID → faster-whisper ASR
    → SeamlessM4T/MarianMT → Coqui XTTS v2 → Speaker + Browser
```

## Models (defaults)

| Stage | Model | Latency CPU |
|-------|-------|-------------|
| Noise | RNNoise | ~2ms |
| VAD | Silero VAD | ~1ms/chunk |
| LID | Whisper tiny (encoder only) | ~50ms |
| ASR | faster-whisper base int8 | ~400ms |
| Translation | MarianMT / SeamlessM4T | 50-300ms |
| TTS | Coqui XTTS v2 / gTTS | 200-1500ms |

## Configuration

Edit `config/config.yaml` or set env vars (e.g. `ASR__BACKEND=google`).

## API

- `GET  /api/status`      — Pipeline health + stats
- `POST /api/translate`   — Text-only translation
- `GET  /api/languages`   — Supported languages
- `WS   /ws/translate`    — Real-time event stream

## Docker

```bash
docker-compose up --build
```

## See `docs/BLUEPRINT.md` for the complete engineering specification.
