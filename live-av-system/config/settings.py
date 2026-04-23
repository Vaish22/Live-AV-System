"""
config/settings.py
------------------
Single source of truth for all configurable parameters.
No other file should hardcode any of these values.
Import with: from config.settings import *
"""

# ---------------------------------------------------------------------------
# Audio capture
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000          # Hz — matches AST model's expected input rate
CHUNK_DURATION = 0.5         # seconds of audio per processing frame
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)   # = 8 000 samples per chunk

# ---------------------------------------------------------------------------
# AST Model (HuggingFace)
# ---------------------------------------------------------------------------
# Music genre classifier (HuBERT fine-tuned on GTZAN — replaces AST/AudioSet)
GENRE_MODEL_ID = "SeyedAli/Musical-genres-Classification-Hubert-V1"
AST_MODEL_ID   = GENRE_MODEL_ID   # legacy alias so old imports don't break

# ---------------------------------------------------------------------------
# Temporal smoothing & confidence gate (see classifier/smoother.py)
# ---------------------------------------------------------------------------
SMOOTHING_WINDOW = 5         # number of recent frames to vote across
CONFIDENCE_THRESHOLD = 0.65  # minimum confidence before triggering a switch

# ---------------------------------------------------------------------------
# BPM / tempo thresholds
# ---------------------------------------------------------------------------
BPM_SLOW_MAX = 90            # bpm <= this → "slow"
BPM_MEDIUM_MAX = 120         # bpm <= this → "medium", else → "fast"

# ---------------------------------------------------------------------------
# Video library
# ---------------------------------------------------------------------------
VIDEO_LIBRARY_PATH = "data/video_library.json"
VIDEO_DIR = "data/videos/"

# ---------------------------------------------------------------------------
# Weighted scoring (see video/selector.py)
# ---------------------------------------------------------------------------
WEIGHT_GENRE = 4             # genre match contributes most to score
WEIGHT_MOOD = 3
WEIGHT_TEMPO = 2
WEIGHT_BPM_RANGE = 1         # fine-grained BPM proximity
BPM_TOLERANCE = 10           # ±BPM window for BPM score to count
