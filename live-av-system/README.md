# Live AV System

A real-time audio analysis and video selection system for live music performances.
Receives a live audio stream, classifies it with a transformer model, and plays the
best matching pre-generated video from a local library.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      live-av-system                         │
│                                                             │
│  NDI Audio Stream (network)                                 │
│        │                                                    │
│        ▼                                                    │
│  ┌─────────────┐    ┌─────────────────┐                    │
│  │ NDIReceiver │───▶│ AudioPreprocessor│                    │
│  │             │    │ (Mel spectrogram)│                    │
│  └─────────────┘    └────────┬────────┘                    │
│        │                     │                              │
│        │ (parallel thread)   ▼                              │
│        │            ┌─────────────────┐                    │
│        │            │  ASTClassifier  │                    │
│        │            │ (HuggingFace    │                    │
│        │            │  transformer)   │                    │
│        ▼            └────────┬────────┘                    │
│  ┌──────────────┐            │                             │
│  │ BPMEstimator │            ▼                             │
│  │  (librosa)   │  ┌──────────────────────┐               │
│  └──────┬───────┘  │  PredictionSmoother  │               │
│         │          │  (temporal smoothing  │               │
│         │          │   + confidence gate)  │               │
│         │          └──────────┬────────────┘               │
│         │                     │                             │
│         └──────────┬──────────┘                            │
│                    ▼                                        │
│           ┌─────────────────┐                              │
│           │  VideoSelector  │◀── VideoLibrary (JSON)       │
│           │ (weighted score)│                               │
│           └────────┬────────┘                              │
│                    ▼                                        │
│           ┌─────────────────┐                              │
│           │   VideoPlayer   │                              │
│           │ (VLC subprocess)│                              │
│           └─────────────────┘                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Pipeline Explained

| Step | Component | What it does |
|------|-----------|--------------|
| 1 | `NDIReceiver` | Captures audio from NDI network stream; falls back to mock sine wave |
| 2 | `AudioPreprocessor` | Applies Hanning window → 128-bin log-Mel spectrogram via torchaudio |
| 3 | `BPMEstimator` | Runs `librosa.beat.beat_track()` in a parallel thread; returns BPM + tempo label |
| 4 | `ASTClassifier` | Runs `MIT/ast-finetuned-audioset-10-10-0.4593` (527-class AudioSet model); maps output to genre + mood |
| 5 | `PredictionSmoother` | Rolling majority vote (10 frames) + confidence gate (≥0.80) → prevents flickering |
| 6 | `VideoSelector` | Weighted scoring (genre×4, mood×3, tempo×2, BPM±10×1) across all library videos |
| 7 | `VideoPlayer` | Launches VLC subprocess in fullscreen loop mode; switches on genre change |

---

## Installation

**Requirements:** Python 3.10+, VLC, NDI Tools (optional)

```bash
# Clone the repo
git clone <repo-url>
cd live-av-system

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Copy environment config
cp .env.example .env
```

**Install VLC:**
- macOS: `brew install --cask vlc` or download from videolan.org
- Linux: `sudo apt install vlc`
- Windows: download from videolan.org

**NDI Tools (optional — for real hardware):**
Download NDI Tools from https://ndi.tv/tools/ and install on your machine.

---

## Running

### With mock audio (no hardware required)

```bash
python main.py --mock
```

This uses a synthetic sine wave as input. All pipeline stages run; VLC launches
in dry-run mode if no video files are present.

### With a real NDI source

```bash
# Auto-discover the first NDI source on the network
python main.py

# Connect to a specific NDI source by name
python main.py --source "MacBook Pro (OBS)"

# Or set via environment variable in .env:
# NDI_SOURCE_NAME=MacBook Pro (OBS)
```

### Running the test suite

```bash
# End-to-end mock pipeline test — no hardware, no API calls
python scripts/test_pipeline.py
```

Expected output:
```
Stage 0: config/settings.py
  ✓  PASS   settings.py imports and values
Stage 1: audio/preprocessor.py → Mel spectrogram
  ✓  PASS   AudioPreprocessor.to_mel_spectrogram()
...
  All tests passed. Pipeline is operational.
```

---

## Adding Videos to the Library

1. **Generate video files:**
   ```bash
   python scripts/generate_library.py
   ```
   This creates `data/prompts.json` with generation prompts for all 48 combinations.
   Submit these prompts to Runway, Stable Diffusion video, or Pika Labs.

2. **Place .mp4 files in `data/videos/`:**
   ```
   data/videos/techno_dark_fast.mp4
   data/videos/jazz_calm_slow.mp4
   ...
   ```

3. **Add custom entries to `data/video_library.json`:**
   ```json
   {
     "filename": "my_custom_video.mp4",
     "genre": "Techno",
     "mood": "dark",
     "tempo": "fast",
     "bpm": 145,
     "duration": 20,
     "source_prompt": "your custom prompt here"
   }
   ```

4. The `VideoLibrary` validates file existence at startup and logs warnings for
   missing files — the system continues with available videos.

---

## Configuration (`config/settings.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SAMPLE_RATE` | `16000` | Audio sample rate in Hz |
| `CHUNK_DURATION` | `2` | Seconds of audio per processing frame |
| `AST_MODEL_ID` | `MIT/ast-finetuned-audioset-10-10-0.4593` | HuggingFace model ID |
| `SMOOTHING_WINDOW` | `10` | Rolling window size for majority vote (frames) |
| `CONFIDENCE_THRESHOLD` | `0.80` | Minimum confidence to trigger a video switch |
| `BPM_SLOW_MAX` | `90` | BPM ≤ this → "slow" |
| `BPM_MEDIUM_MAX` | `120` | BPM ≤ this → "medium" |
| `WEIGHT_GENRE` | `4` | Genre match score weight |
| `WEIGHT_MOOD` | `3` | Mood match score weight |
| `WEIGHT_TEMPO` | `2` | Tempo match score weight |
| `WEIGHT_BPM_RANGE` | `1` | BPM proximity score weight (±10 BPM) |
| `BPM_TOLERANCE` | `10` | BPM window for BPM score to count |

---

## Temporal Smoothing & Confidence Gate

### Why temporal smoothing?

The AST classifier runs on 2-second chunks and can produce a different genre
prediction on every frame. Without smoothing, videos would switch every few
seconds — disruptive during a live performance.

**Solution:** A rolling window of the last 10 predictions takes a **majority vote**.
The classifier must *consistently* see the same genre for `SMOOTHING_WINDOW / 2 + 1`
frames before it becomes the "stable" genre. At 2 s per frame, this means ~10 seconds
of consistent classification before any switch.

### Why confidence gating?

Even after smoothing, the classifier might output a "stable" genre with low
confidence — for example, during applause, silence, or a heavily reverbed intro
where no genre clearly dominates.

**Solution:** A switch only fires when confidence ≥ `CONFIDENCE_THRESHOLD` (0.80).
This ensures the classifier is strongly certain before any visual change occurs.

### Both conditions must be true to switch:
```
should_switch = (stable_genre != current_genre) AND (confidence >= threshold)
```

---

## Docker

```bash
# Build the image
docker build -t live-av-system .

# Run with mock audio
docker run --rm live-av-system python main.py --mock

# Run with GPU (if available)
docker run --rm --gpus all live-av-system python main.py --mock
```

Note: NDI and VLC require special host networking and display access in Docker.
For live performance use, running directly on the host is recommended.
