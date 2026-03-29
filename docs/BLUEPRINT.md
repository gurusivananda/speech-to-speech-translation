# 🌐 Real-Time Speech-to-Speech Machine Translation System
## Complete Engineering Blueprint

---

## 1. SYSTEM ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     VoiceBridge — Pipeline Architecture                  │
└─────────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐
  │ Microphone   │  Raw PCM float32, 16kHz, Mono
  │ (sounddevice)│  Chunk size: 30ms (480 samples)
  └──────┬───────┘
         │ asyncio.Queue (non-blocking)
         ▼
  ┌──────────────────┐
  │ Noise Suppressor │  RNNoise (48kHz) or noisereduce (any SR)
  │                  │  Latency: ~2ms per 30ms frame
  └──────┬───────────┘
         │ clean float32 PCM chunks
         ▼
  ┌──────────────────┐
  │ Voice Activity   │  Silero VAD (neural, 1ms/chunk)
  │ Detector (VAD)   │  OR WebRTC VAD (0.1ms/chunk)
  │                  │  State: SILENCE → SPEAKING → UTTERANCE
  └──────┬───────────┘
         │ Complete utterances (np.ndarray, 0.25s – 30s)
         ▼
  ┌──────────────────┐
  │ Language ID      │  Whisper encoder-only pass (no decode)
  │ (LID)            │  Returns: language_code + probability
  │                  │  Fallback: langdetect on ASR text
  └──────┬───────────┘
         │ (audio, language_code)
         ▼
  ┌──────────────────┐
  │ ASR              │  faster-whisper (CTranslate2 backend)
  │ (Speech → Text)  │  Models: tiny→large-v3
  │                  │  Word-level timestamps
  └──────┬───────────┘
         │ (text, language, confidence, segments)
         ▼
  ┌──────────────────┐
  │ Translation      │  SeamlessM4T / MarianMT / Google / Azure
  │ Engine           │  100+ language pairs
  │                  │  Beam search, length penalty
  └──────┬───────────┘
         │ (translated_text, target_language)
         ▼
  ┌──────────────────┐
  │ TTS              │  Coqui XTTS v2 / gTTS / ElevenLabs / Polly
  │ (Text → Speech)  │  Multilingual neural vocoder
  │                  │  Output: float32 WAV at 22050Hz
  └──────┬───────────┘
         │ (audio_np_array, sample_rate)
         ▼
  ┌──────────────────┐
  │ Audio Output     │  sounddevice playback (non-blocking queue)
  │ + WebSocket      │  + base64 WAV → browser via WS
  └──────────────────┘
         │
         │ All stages emit PipelineEvents
         ▼
  ┌──────────────────────────────────────────────┐
  │  FastAPI Server  /ws/translate (WebSocket)    │
  │  → React Dashboard (real-time UI updates)    │
  └──────────────────────────────────────────────┘
```

### Data Flow Table

| Stage            | Input            | Output           | Latency (CPU) |
|------------------|------------------|------------------|---------------|
| Mic Capture      | Hardware audio   | float32 chunks   | 30ms chunks   |
| Noise Suppressor | Noisy PCM        | Clean PCM        | ~2ms          |
| VAD              | PCM chunks       | Utterance buffer | ~1ms/chunk    |
| LID              | Audio utterance  | Language code    | ~50ms         |
| ASR (Whisper)    | Audio utterance  | Text + segments  | 200–2000ms    |
| Translation      | Source text      | Target text      | 50–500ms      |
| TTS              | Target text      | Audio samples    | 200–2000ms    |
| Playback         | Audio samples    | Speaker output   | ~5ms          |

---

## 2. TECHNOLOGY STACK (FINALIZED)

### Backend
**Python 3.11** — Excellent async support, rich ML ecosystem, asyncio for concurrent pipeline stages.

### Frontend
**Vanilla HTML/CSS/JS** — No build step, instant deployment, WebSocket-native. React adds complexity without benefit for a real-time dashboard with ~10 interactive elements.

### Models

| Component | Primary Choice | Justification |
|-----------|---------------|---------------|
| ASR | **faster-whisper** (base) | 4-8x faster than OpenAI Whisper, CPU int8 support, 99 languages |
| LID | **Whisper encoder** (tiny) | Already loaded, no extra model; encoder-only = fast |
| Translation | **SeamlessM4T v2** | Single model for all 100+ pairs; or MarianMT for speed |
| Noise | **RNNoise** | C extension, <2ms latency, LSTM-based, excellent SNR |
| VAD | **Silero VAD** | SOTA neural, ~1ms/chunk, handles overlapping speech |
| TTS | **Coqui XTTS v2** | Best offline multilingual quality, voice cloning |

### Libraries
```
sounddevice       — Low-latency audio I/O (PortAudio wrapper)
faster-whisper    — CTranslate2-optimised Whisper inference
transformers      — SeamlessM4T, MarianMT, mBART
TTS               — Coqui TTS (XTTS v2)
silero-vad        — Neural voice activity detection
noisereduce       — Spectral gating noise reduction
fastapi           — Async REST + WebSocket server
uvicorn           — ASGI server
asyncio           — Concurrent pipeline orchestration
numpy/scipy       — Audio processing primitives
librosa           — Resampling, audio loading
```

### Streaming Method
**asyncio.Queue** between pipeline stages + **WebSocket** to browser. Audio chunks are 30ms (480 samples at 16kHz). VAD accumulates chunks into utterances of 0.25–30s.

### Deployment
- **Local**: `python main.py --mode full`
- **Docker**: `docker-compose up`
- **Cloud**: Any VM with Docker (AWS EC2, GCP, Azure VM). GPU recommended for large models.

---

## 3. MODULE-BY-MODULE DESIGN

### Module 1: Microphone Input
**Tool**: `sounddevice.InputStream`
**Input**: Hardware microphone
**Output**: `np.ndarray` float32 PCM, shape `(480,)`, range `[-1, 1]`
**Processing**:
1. Open InputStream at 16kHz, mono, blocksize=480 (30ms)
2. `callback` copies indata to thread-safe `queue.Queue`
3. Async iterator reads from queue in main event loop
**Latency**: 30ms (one chunk), hardware-dependent

### Module 2: Noise Suppression
**Tool**: RNNoise (primary), noisereduce (fallback)
**Input**: Noisy float32 PCM at 16kHz
**Output**: Clean float32 PCM at 16kHz
**Processing**:
1. Upsample 16kHz → 48kHz (RNNoise native)
2. Process in 480-sample frames (10ms at 48kHz)
3. Convert float32 ↔ int16 for RNNoise API
4. Downsample 48kHz → 16kHz
5. Clip output to [-1, 1]
**Latency**: ~2ms per 30ms input frame

### Module 3: Voice Activity Detection
**Tool**: Silero VAD (PyTorch), WebRTC VAD (fallback)
**Input**: 512-sample float32 chunks at 16kHz
**Output**: `Utterance` objects (complete speech segments)
**Processing**:
1. Feed chunk to Silero → speech probability [0, 1]
2. State machine: SILENCE → (N frames above threshold) → SPEAKING
3. SPEAKING → (M frames of silence) → emit Utterance
4. Pre-roll buffer: include 150ms before speech onset
**Latency**: ~1ms per 30ms chunk

### Module 4: Language Identification
**Tool**: Whisper encoder (tiny model)
**Input**: Audio utterance (float32)
**Output**: `LIDResult` with `language`, `language_name`, `confidence`
**Processing**:
1. Run Whisper's `detect_language()` — encoder only, no decoding
2. Returns probability distribution over 99 languages
3. If confidence < 0.75, run langdetect on ASR text as fallback
4. Cache last 3 detections for stability
**Latency**: ~50ms (tiny model, CPU)

### Module 5: ASR (Automatic Speech Recognition)
**Tool**: faster-whisper (CTranslate2)
**Input**: Complete utterance float32 at 16kHz
**Output**: `ASRResult` with text, language, confidence, word timestamps
**Processing**:
1. Resample if needed (always 16kHz for Whisper)
2. `model.transcribe()` with beam_size=5, word_timestamps=True
3. Collect segment generator → join text
4. Word timestamps enable subtitle sync
**Latency**: 200ms (tiny), 400ms (base), 1000ms (small), 2000ms+ (medium)

### Module 6: Translation Engine
**Tool**: SeamlessM4T v2 (primary), MarianMT (fast fallback)
**Input**: Source text + source/target language codes
**Output**: `TranslationResult` with translated text
**Processing**:
1. Map BCP-47 codes to model-specific codes (e.g. "en" → "eng" for Seamless)
2. Tokenise with AutoProcessor
3. `model.generate()` with beam_size=4, max_new_tokens=256
4. Decode output tokens → string
5. Short-circuit if source == target language
**Latency**: 50–200ms (MarianMT CPU), 200–800ms (SeamlessM4T CPU)

### Module 7: Text-to-Speech
**Tool**: Coqui XTTS v2 (primary), gTTS (MVP fallback)
**Input**: Translated text + target language code
**Output**: `TTSResult` with float32 audio + sample rate
**Processing**:
1. Map BCP-47 to model language name (e.g. "zh" → "zh-cn")
2. `tts.tts()` → list of float samples
3. Normalise to float32
4. Encode as base64 WAV for browser delivery
**Latency**: ~1000ms (XTTS CPU), ~200ms (gTTS), ~100ms (ElevenLabs)

### Module 8: Audio Output
**Tool**: `sounddevice.play()` (local), HTML5 Audio (browser)
**Input**: float32 PCM array + sample rate
**Output**: Speaker audio
**Processing**:
1. Queue audio into background thread
2. Resample to output device rate if needed
3. `sd.play(audio, blocking=True)` in playback thread
4. Simultaneously send base64 WAV to WebSocket clients
**Latency**: <5ms to speakers (sounddevice buffer), network for WebSocket

---

## 4. PROJECT FOLDER STRUCTURE

```
speech_translator/
│
├── main.py                   # Entry point — CLI orchestrator
│
├── config/
│   ├── __init__.py
│   ├── settings.py           # Typed dataclass config
│   └── config.yaml           # Default configuration
│
├── audio/
│   ├── __init__.py
│   ├── capture.py            # MicrophoneStream, AudioFileStream
│   ├── noise_suppression.py  # RNNoise, noisereduce, passthrough
│   └── playback.py           # AudioPlayer (queued, non-blocking)
│
├── vad/
│   ├── __init__.py
│   └── detector.py           # VADProcessor, SileroVAD, WebRTCVAD, Utterance
│
├── asr/
│   ├── __init__.py
│   ├── recognizer.py         # ASREngine, WhisperASR, GoogleASR, AzureASR
│   └── language_id.py        # LanguageIdentifier, WhisperLID, TextLID
│
├── translation/
│   ├── __init__.py
│   └── engine.py             # TranslationEngine, Seamless, Marian, Google, Azure
│
├── tts/
│   ├── __init__.py
│   └── synthesizer.py        # TTSEngine, CoquiTTS, GTTS, ElevenLabs, Polly
│
├── pipeline/
│   ├── __init__.py
│   └── coordinator.py        # PipelineCoordinator, PipelineEvent
│
├── api/
│   ├── __init__.py
│   └── server.py             # FastAPI app, WebSocket, REST endpoints
│
├── ui/
│   └── index.html            # Full real-time dashboard (VoiceBridge)
│
├── models/                   # Downloaded model weights (gitignored)
│   ├── whisper-base/
│   ├── seamless-m4t-large/
│   └── xtts_v2/
│
├── tests/
│   └── test_pipeline.py      # Unit + integration + latency tests
│
├── utils/
│   └── logger.py             # Logging setup
│
├── output/                   # Saved audio output files
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 5. END-TO-END EXECUTION FLOW

```
User opens mouth and speaks "Bonjour"
         │
         ▼  t=0ms
[Mic] sounddevice callback fires every 30ms
         │  30ms chunks enter asyncio.Queue
         ▼  t=30ms
[Noise] RNNoise processes each 30ms chunk
         │  SNR improved, background noise reduced
         ▼  t=32ms
[VAD] Silero processes 512-sample chunk
  → prob=0.02 (silence) → prob=0.03 → prob=0.71 (speech!)
  → State: SILENCE → SPEAKING at t=120ms
  → Accumulates audio into speech buffer
  → "Bonjour comment allez-vous?" spoken
  → 700ms of silence detected at t=2100ms
  → State: SPEAKING → emits Utterance (2.1s of audio)
         │
         ▼  t=2100ms  (Utterance emitted as task)
[LID] Whisper encoder (tiny, fast)
  → detect_language() → {"fr": 0.94, "es": 0.03, ...}
  → Returns: language="fr", confidence=0.94
  → Emits PipelineEvent(stage="lid", source_language="fr")
  → UI updates: detected language panel shows "French 94%"
         │
         ▼  t=2150ms
[ASR] faster-whisper (base, int8, CPU)
  → transcribe(audio, language="fr", beam_size=5)
  → text = "Bonjour, comment allez-vous aujourd'hui?"
  → Latency: ~380ms
  → Emits PipelineEvent(stage="asr", transcription=...)
  → UI updates: Transcription panel shows French text
         │
         ▼  t=2530ms
[Translation] SeamlessM4T or MarianMT
  → translate("Bonjour...", "fr", "en")
  → "Hello, how are you doing today?"
  → Latency: ~200ms
  → Emits PipelineEvent(stage="translation", translated_text=...)
  → UI updates: Translation panel shows English text
         │
         ▼  t=2730ms
[TTS] Coqui XTTS v2 or gTTS
  → synthesize("Hello, how are you doing today?", language="en")
  → Returns float32 audio array, 22050Hz
  → Latency: ~800ms
  → Emits PipelineEvent(stage="tts", tts_audio_b64=...)
  → UI: loads and auto-plays audio
         │
         ▼  t=3530ms
[Playback] sounddevice.play() + HTML5 Audio
  → User hears "Hello, how are you doing today?" in English

TOTAL LATENCY: ~3.5s on CPU (whisper base)
              ~1.2s on GPU (whisper base, XTTS GPU)
```

---

## 6. REAL-TIME OPTIMIZATION STRATEGY

### Chunk-based Streaming
```python
CHUNK_MS = 30          # 30ms chunks → 33 chunks/second
SAMPLE_RATE = 16000    # Hz
CHUNK_FRAMES = 480     # samples per chunk

# Never block: use non-blocking queue
q = queue.Queue(maxsize=100)  # Drop if consumer is too slow
```

### Buffer Management
- **Pre-roll buffer**: 150ms of audio before speech onset (captures word beginnings)
- **VAD accumulation**: Keep a deque of recent chunks, prepend to utterance
- **Queue maxsize=100**: If pipeline falls behind, oldest chunks are dropped (not crashed)
- **TTS playback queue**: Never block ASR/translation while audio is playing

### Parallel Processing
```python
# Each utterance is processed as an independent async task
asyncio.create_task(coordinator._process_utterance(utterance))
# → While utterance N is being translated, utterance N+1 can be transcribed
# → ASR, Translation, TTS run in thread pool (run_in_executor)
```

### Async Execution Strategy
```python
# CPU-bound ML inference runs in ThreadPoolExecutor
result = await loop.run_in_executor(None, model.predict, audio)
# → asyncio event loop never blocks
# → Multiple utterances can be in-flight simultaneously
```

### Latency Reduction Tips
1. **Use tiny Whisper for LID** — only encoder runs, no beam search
2. **Pre-load all models at startup** — no cold-start penalty per utterance
3. **CTranslate2 int8** — 4x faster than FP32 Whisper on CPU
4. **MarianMT over SeamlessM4T** — 5x faster for common language pairs
5. **gTTS as TTS fallback** — cloud API is faster than local XTTS on CPU
6. **GPU acceleration** — all models support CUDA; reduces latency by 5-10x

---

## 7. MODEL SELECTION STRATEGY

### ASR Model Selection

| Model | Size | CPU Speed | GPU Speed | Accuracy | Recommendation |
|-------|------|-----------|-----------|----------|----------------|
| Whisper tiny | 39MB | 0.05x RT | 0.01x RT | Good | MVP/fast demo |
| **Whisper base** | **74MB** | **0.1x RT** | **0.02x RT** | **Better** | **Hackathon default** |
| Whisper small | 244MB | 0.3x RT | 0.05x RT | Great | Production |
| Whisper medium | 769MB | 1.0x RT | 0.1x RT | Excellent | High accuracy |
| Whisper large-v3 | 1.5GB | 4x RT | 0.2x RT | Best | Max quality |

> **"RT" = Real-Time factor**. 0.1x means 10s of audio takes 1s to process.

### Translation Model Selection

| Model | Speed (CPU) | Quality | Languages | Recommendation |
|-------|-------------|---------|-----------|----------------|
| **MarianMT** | **~50ms** | Good | Pair-specific | **Best for speed** |
| SeamlessM4T | ~300ms | Excellent | 100+ all-in-one | Best for quality |
| mBART-50 | ~200ms | Great | 50 languages | Good middle ground |
| Google Translate | ~100ms cloud | Best | 130+ | Needs internet/key |

### TTS Model Selection

| Model | Latency CPU | Quality | Languages | Recommendation |
|-------|-------------|---------|-----------|----------------|
| gTTS | ~500ms cloud | Decent | 30+ | **MVP — no download** |
| **Coqui XTTS v2** | **~1500ms** | **Excellent** | **16+** | **Best offline** |
| ElevenLabs | ~200ms cloud | Best | 29+ | Premium demos |
| Amazon Polly | ~200ms cloud | Great | 60+ | Reliable cloud |

---

## 8. MEMORY AND PERFORMANCE DESIGN

### CPU vs GPU Usage

```
CPU (Intel i7, 8-core):
  Whisper base int8:    ~800MB RAM, ~2 cores, ~400ms/utterance
  MarianMT:             ~300MB RAM, ~2 cores, ~50ms/utterance  
  Coqui XTTS v2:        ~2GB RAM, ~4 cores, ~1500ms/utterance
  Total recommended:    16GB RAM minimum

GPU (NVIDIA RTX 3080, 10GB VRAM):
  Whisper base float16: ~200MB VRAM, ~80ms/utterance
  SeamlessM4T:          ~4GB VRAM, ~150ms/utterance
  Coqui XTTS v2:        ~2GB VRAM, ~200ms/utterance
  Total VRAM needed:    ~8GB (for all large models simultaneously)
```

### RAM Considerations
- Model weights are loaded once at startup (not per-utterance)
- Audio buffers: 30s of float32 at 16kHz = ~1.9MB maximum
- Translation cache: LRU cache for repeated phrases (saves latency)
- Keep `torch.no_grad()` everywhere — prevents gradient graph accumulation

### Streaming Memory Buffers
```python
# Bounded queues prevent memory blowup
audio_q = asyncio.Queue(maxsize=100)   # ~100 × 30ms = 3s of audio
tts_q   = asyncio.Queue(maxsize=5)     # 5 TTS results buffered

# VAD pre-roll: deque with maxlen prevents unbounded growth
pre_roll = deque(maxlen=5)  # 150ms pre-roll maximum
```

### Handling Large Audio Loads
- Long utterances (>30s): VAD will close the utterance at silence boundaries
- Very fast speakers: Silero VAD threshold can be increased to be more aggressive
- Multiple speakers: Speaker diarization (advanced feature) splits audio by speaker

---

## 9. MINIMUM VIABLE PRODUCT (MVP)

### MVP Architecture (3 hours to build)

```
Mic → gTTS + WebRTC VAD → Whisper tiny → MarianMT → gTTS → Speaker
```

### MVP Features
- English source only (or auto-detect)
- Translate to one target language
- Terminal output (no UI)
- Local speakers only (no WebSocket)

### MVP Code (30 lines)
```python
# mvp.py — Minimal working demo
import sounddevice as sd, numpy as np, queue, asyncio
from faster_whisper import WhisperModel
from googletrans import Translator
from gtts import gTTS
import io, pydub, sounddevice as sd

# Load models
asr = WhisperModel("tiny", device="cpu", compute_type="int8")
translator = Translator()

def record_until_silence(sr=16000, silence_s=1.5, max_s=10):
    q = queue.Queue()
    buf = []
    silence = 0
    with sd.InputStream(samplerate=sr, channels=1, dtype='float32',
                        callback=lambda d,f,t,s: q.put(d[:,0].copy())):
        while silence < silence_s * (sr/512):
            chunk = q.get()
            buf.extend(chunk)
            silence = silence + 1 if np.max(np.abs(chunk)) < 0.01 else 0
    return np.array(buf, dtype=np.float32)

while True:
    print("Speak...")
    audio = record_until_silence()
    segs, _ = asr.transcribe(audio, beam_size=1)
    text = " ".join(s.text for s in segs)
    print(f"You said: {text}")
    result = translator.translate(text, dest='es')
    print(f"Spanish: {result.text}")
    tts = gTTS(result.text, lang='es')
    buf = io.BytesIO()
    tts.write_to_fp(buf); buf.seek(0)
    seg = pydub.AudioSegment.from_mp3(buf)
    arr = np.array(seg.get_array_of_samples(), dtype=np.float32) / 32768
    sd.play(arr, samplerate=seg.frame_rate, blocking=True)
```

### MVP Expected Behavior
- User speaks → ~5-8 second latency end-to-end (on CPU)
- Good enough for demos, shows the concept clearly
- Swap to faster models once MVP is validated

---

## 10. ADVANCED FEATURES (FOR WINNING)

### 1. Streaming ASR (Chunk-level transcription)
Process audio in overlapping windows → display partial transcriptions in real-time before utterance ends. Use Whisper's `condition_on_previous_text=True` for coherence.

### 2. Speaker Diarization
Integrate `pyannote.audio` (diarization pipeline). Identify "Speaker 1", "Speaker 2" → apply different TTS voices per speaker. Critical for multi-person conversations.

### 3. Confidence Scoring & Quality Indicator
- ASR confidence from Whisper segment avg_logprob
- Translation quality: BLEU-like self-score using round-trip translation
- UI: colour-coded quality badges (green/yellow/red)

### 4. Multi-target Broadcasting
Translate one speech utterance to 5+ languages simultaneously (asyncio.gather). Each language gets its own WebSocket channel. Used in UN-style interpreting scenarios.

### 5. Voice Cloning
Coqui XTTS v2 can clone voices. Record 5-10s of reference audio → synthesised speech preserves the original speaker's voice characteristics in the target language.

### 6. Hotword Detection
Integrate Porcupine wake-word detection. Activate pipeline only when "Hey Translate" is spoken — saves compute, enables hands-free use.

### 7. Real-time Conversation Mode
Bidirectional mode: Person A speaks language X → translated to Y for Person B → Person B responds in Y → translated back to X. Smart PTT (push-to-talk) prevents echo.

### 8. UI Visualization Extras
- 3D rotating globe for language detection
- Live waveform spectral display (FFT heatmap)
- Word-level highlight sync (uses Whisper timestamps)
- Conversation timeline with speakers

---

## 11. USER INTERFACE DESIGN

### VoiceBridge Dashboard (included in `ui/index.html`)

```
┌─────────────────────────────────────────────────────────┐
│  🌐 VoiceBridge    Real-Time Speech Translation          │
│                                          ● Pipeline Ready│
├─────────────────────────────────────────────────────────┤
│                                                          │
│         ○  ○  ○                    ┌──────────────────┐ │
│      ┌──────────┐    Waveform      │ ⚡ Pipeline       │ │
│      │   🎙️    │   ▃▅▆▇▆▅▃▂      │ VAD     2ms ████ │ │
│      │ [CLICK]  │                  │ ASR   320ms ████ │ │
│      └──────────┘   🔍 Auto-Det   │ Trans  80ms ██   │ │
│                     ⇄             │ TTS   800ms ████ │ │
│      [English ▾] [⇄] [Spanish ▾] │ Total: 1.2s      │ │
│                                   ├──────────────────┤ │
│ ┌─────────────────────────┐        │ 🔍 Detection      │ │
│ │ 📝 Transcription  [ES]  │        │ French  94%  ●   │ │
│ │                         │        ├──────────────────┤ │
│ │ Bonjour, comment        │        │ 🔊 Audio Player   │ │
│ │ allez-vous aujourd'hui? │        │ ▶ ──────────────  │ │
│ └─────────────────────────┘        ├──────────────────┤ │
│ ┌─────────────────────────┐        │ 📋 History        │ │
│ │ 🌐 Translation    [EN]  │        │ FR→EN  just now   │ │
│ │                         │        │ Hello, how are... │ │
│ │ Hello, how are you      │        ├──────────────────┤ │
│ │ doing today?            │        │ ES→EN  2min ago   │ │
│ └─────────────────────────┘        └──────────────────┘ │
│                                                          │
│ Utterances: 12 │ Avg: 1.4s │ Session: 4:23              │
│ 🎤→🔍→📝→🌐→🔊  (pipeline stage indicators)           │
└─────────────────────────────────────────────────────────┘
```

**Features implemented in `ui/index.html`:**
- Animated microphone button with ripple rings
- Real-time waveform visualiser (FFT bars)
- Source/target language selectors with swap button
- Live latency meters per pipeline stage
- Language detection panel with confidence
- Inline audio player with progress bar + auto-play
- Translation history feed (last 20 utterances)
- Pipeline stage indicator (VAD→LID→ASR→TRANS→TTS)
- Session statistics footer
- WebSocket connection with demo mode fallback

---

## 12. DEPLOYMENT STRATEGY

### Option A: Local (Development/Demo)
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Install ffmpeg for audio format support
# macOS: brew install ffmpeg
# Ubuntu: apt-get install ffmpeg

# 3. Run full system (pipeline + API server)
python main.py --mode full

# 4. Open browser
open http://localhost:8000
```

### Option B: Docker (Reproducible)
```bash
# Build and run
docker-compose up --build

# Access
# API:  http://localhost:8000
# UI:   http://localhost:8000/
# Docs: http://localhost:8000/docs
```

### Option C: Cloud (Production)
```bash
# AWS EC2 example (g4dn.xlarge for GPU)
terraform apply  # or manual setup

# On the instance:
git clone <repo>
docker-compose up -d

# With SSL (recommended for browser mic access)
# Browser requires HTTPS for getUserMedia()
# Use Caddy or nginx as reverse proxy with Let's Encrypt
```

### Microphone Access Note
Browsers require HTTPS for `getUserMedia()` (microphone access) when not on localhost. For cloud deployment, put a TLS reverse proxy (nginx, Caddy) in front of the FastAPI server.

---

## 13. TESTING STRATEGY

### Unit Tests
```bash
pytest tests/test_pipeline.py -v
```

Tests included:
- `TestNoiseSuppression` — passthrough, noisereduce, disabled
- `TestVAD` — silence produces no utterances, WebRTC init
- `TestASR` — Whisper loads and transcribes, factory pattern
- `TestTranslation` — same-language no-op, Google API
- `TestTTS` — gTTS synthesizes, empty text handling

### Latency Benchmarks
```bash
pytest tests/test_pipeline.py::TestLatency -v -s
```
Measures and asserts:
- ASR < 5000ms (tiny model, synthetic audio)
- Translation < 3000ms
- TTS < 5000ms
- Total pipeline < 13000ms (CPU, all tiny models)

### Accuracy Validation
```python
# Test with known audio fixtures
# Compare ASR output to ground truth transcription
# Use Word Error Rate (WER) metric: pip install jiwer
from jiwer import wer
error_rate = wer(reference, hypothesis)
assert error_rate < 0.15  # < 15% WER for good ASR
```

### End-to-End Robustness
- Test with noisy background (café noise, fan noise)
- Test with accented speech
- Test with very fast/slow speakers
- Test with short utterances (<0.5s)
- Test with language switching mid-session

---

## 14. FULL PSEUDOCODE

```python
# ═══════════════════════════════════════════════════════════════
# REAL-TIME SPEECH-TO-SPEECH TRANSLATION — PSEUDOCODE
# ═══════════════════════════════════════════════════════════════

# STARTUP PHASE
load_config()
load_noise_suppressor(backend="rnnoise")
load_vad_model(backend="silero", threshold=0.5)
load_lid_model(backend="whisper-tiny")
load_asr_model(backend="whisper-base", device=cpu|gpu)
load_translation_model(backend="seamless|marian")
load_tts_model(backend="coqui|gtts")
start_audio_player()
start_api_server(port=8000)

# MAIN PIPELINE LOOP
open_microphone_stream(sr=16000, chunk_ms=30):
  LOOP forever:
    chunk ← mic.read(30ms)                          # 480 float32 samples

    # Stage 1: Noise suppression
    clean_chunk ← noise_suppressor.process(chunk)   # ~2ms

    # Stage 2: Voice Activity Detection
    vad_state, utterance ← vad.process(clean_chunk) # ~1ms

    IF vad_state == UTTERANCE_COMPLETE:
      # All remaining stages run as async task (non-blocking)
      schedule_task: process_utterance(utterance)

    END IF
  END LOOP

ASYNC FUNCTION process_utterance(utterance):

  # Stage 3: Language Identification
  lid_result ← lid.detect(utterance.audio)          # ~50ms
  source_lang ← lid_result.language                 # e.g. "fr"
  emit_event(stage="lid", language=source_lang, confidence=lid_result.confidence)

  # Stage 4: ASR
  asr_result ← asr.transcribe(utterance.audio,      # 200-2000ms
                               language=source_lang)
  text ← asr_result.text                            # "Bonjour..."

  IF text is empty: RETURN

  # Refine LID using text
  source_lang ← text_lid.refine(text, lid_result)
  emit_event(stage="asr", text=text, latency=asr_result.latency_ms)

  # Stage 5: Translation
  IF source_lang != target_lang:
    trans_result ← translation.translate(           # 50-500ms
                      text, source_lang, target_lang)
    translated ← trans_result.translated_text
  ELSE:
    translated ← text
  emit_event(stage="translation", text=translated, latency=trans_result.latency_ms)

  # Stage 6: TTS
  tts_result ← tts.synthesize(translated, target_lang)  # 200-2000ms
  audio_array ← tts_result.audio                    # float32 PCM
  emit_event(stage="tts", audio=to_base64_wav(audio_array))

  # Stage 7: Playback
  audio_player.play(audio_array)                    # <5ms (non-blocking)
  websocket.broadcast(to_base64_wav(audio_array))   # → browser plays

  # Stage 8: History & Stats
  history.add(text, translated, source_lang, target_lang)
  stats.update(total_latency=now() - utterance.start_time)

END FUNCTION
```

---

## 15. HACKATHON EXECUTION PLAN

### 24-Hour Build Plan (3 team members)

```
HOUR 0–2: SETUP & FOUNDATIONS
  Person A: Environment setup, requirements.txt, config system
  Person B: Audio capture + noise suppression module
  Person C: UI skeleton (HTML/CSS, no JS yet)

HOUR 2–5: CORE PIPELINE
  Person A: VAD module (Silero + state machine)
  Person B: ASR module (faster-whisper integration)
  Person C: Translation module (MarianMT first, SeamlessM4T later)

HOUR 5–8: INTEGRATION
  All: Pipeline coordinator (connect all modules)
  Person A: Test E2E with audio files
  Person B: FastAPI server + WebSocket
  Person C: UI JavaScript (WebSocket client + waveform)

HOUR 8–12: TTS + AUDIO OUTPUT
  Person A: TTS module (gTTS first, then Coqui)
  Person B: Audio playback module
  Person C: UI audio player + history feed

HOUR 12–16: DEBUGGING & LATENCY
  All: Debug E2E pipeline with real microphone
  Person A: Latency profiling, optimize bottlenecks
  Person B: Error handling, reconnection logic
  Person C: UI polish, latency meters, stage indicators

HOUR 16–20: ADVANCED FEATURES
  Person A: Multi-language support, confidence scoring
  Person B: Docker deployment
  Person C: Demo script preparation

HOUR 20–24: PRESENTATION PREP
  All: Record demo video
  Person A: Slide deck (architecture diagram, benchmarks)
  Person B: Live demo rehearsal
  Person C: README, documentation, submission

DELIVERABLES CHECKLIST:
  ✅ Working real-time pipeline (mic → speaker)
  ✅ 10+ language pairs demonstrated
  ✅ Web dashboard with live latency display
  ✅ Docker deployment ready
  ✅ Sub-2s latency on GPU, Sub-5s on CPU
  ✅ Demo video (2-3 minutes)
```

### 48-Hour Build Plan (additional polish)

```
HOURS 24–32: Quality improvements
  - Upgrade to Whisper large-v3 if GPU available
  - Add SeamlessM4T for better translation quality
  - Voice cloning demo (Coqui XTTS speaker reference)
  - Speaker diarization integration

HOURS 32–40: Advanced features
  - Multi-target simultaneous translation
  - Conversation mode (bidirectional)
  - Confidence scoring with visual feedback
  - Word-level highlight sync

HOURS 40–48: Production hardening
  - Cloud deployment (AWS/GCP) with HTTPS
  - Load testing, edge case handling
  - Comprehensive test suite
  - Final demo polish and rehearsal
```

---

## QUICK START

```bash
git clone <repository>
cd speech_translator

# Install dependencies
pip install -r requirements.txt

# Run (CPU, demo mode)
python main.py --mode full

# Open browser
open http://localhost:8000

# OR run pipeline-only (terminal output)
python main.py --mode pipeline --debug

# OR with Docker
docker-compose up --build
```

## KEY DECISIONS SUMMARY

| Decision | Choice | Reason |
|----------|--------|--------|
| ASR | faster-whisper base | 4-8x faster than OpenAI Whisper |
| LID | Whisper encoder | Reuses ASR model, ~50ms |
| Noise | RNNoise | 2ms latency, LSTM-based |
| VAD | Silero VAD | SOTA accuracy, 1ms/chunk |
| Translation | MarianMT | 50ms on CPU; Seamless for quality |
| TTS | gTTS (MVP) / Coqui (prod) | No download vs quality |
| Server | FastAPI + WebSocket | Async, low latency streaming |
| Audio I/O | sounddevice | Lowest latency PortAudio wrapper |
| Config | YAML + dataclasses | Type-safe, env var override |
| Deployment | Docker | Reproducible, portable |
