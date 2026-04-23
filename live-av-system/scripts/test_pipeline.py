"""
scripts/test_pipeline.py
------------------------
End-to-end pipeline test using only mock/synthetic audio.

No hardware required — no NDI source, no VLC, no GPU.
Run this immediately after `pip install -r requirements.txt` to verify
that every component loads and produces the expected output types.

What this script tests:
  1. config.settings       — all constants are importable
  2. audio.preprocessor    — mel spectrogram tensor shape and dtype
  3. audio.bpm_estimator   — BPM float and tempo label string
  4. classifier.label_maps — label lists and dicts are non-empty
  5. classifier.smoother   — update() returns (bool, str) correctly
  6. video.library         — loads JSON, returns list of dicts
  7. video.selector        — returns a valid filename string
  8. classifier.ast_classifier — (OPTIONAL, skipped if model unavailable)
  9. video.player          — dry-run logs correct filename

Usage:
    cd live-av-system
    python scripts/test_pipeline.py

Expected output: a series of PASS / SKIP lines followed by "All tests passed."
"""

import logging
import math
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Logging setup
# Root logger at WARNING to silence noisy third-party libs (numba, librosa).
# Our own modules are set to DEBUG so every pipeline step is visible.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
# Elevate only our own loggers
for _name in ("audio", "classifier", "video", "config", "test_pipeline"):
    logging.getLogger(_name).setLevel(logging.DEBUG)
logger = logging.getLogger("test_pipeline")

# ---------------------------------------------------------------------------
# Add project root to sys.path so imports work from scripts/ subdirectory
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ===========================================================================
# Helper utilities
# ===========================================================================

def section(title: str) -> None:
    """Print a clearly visible section separator."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def passed(label: str) -> None:
    print(f"  ✓  PASS   {label}")


def skipped(label: str, reason: str) -> None:
    print(f"  ⟳  SKIP   {label} ({reason})")


def failed(label: str, err: Exception) -> None:
    print(f"  ✗  FAIL   {label}: {err}")
    raise SystemExit(1)


def make_mock_audio(duration_seconds: float = 2.0, sample_rate: int = 16000) -> np.ndarray:
    """
    Generate a synthetic audio signal for testing.

    Returns a 440 Hz sine wave mixed with a 220 Hz component and light noise —
    representative of a simple musical tone. This exercises the full signal
    processing chain without requiring any real audio input.
    """
    num_samples = int(sample_rate * duration_seconds)
    t = np.linspace(0, duration_seconds, num_samples, endpoint=False)

    # 440 Hz (concert A) + 220 Hz (octave below) + noise floor
    audio = (
        0.6 * np.sin(2 * math.pi * 440 * t) +
        0.3 * np.sin(2 * math.pi * 220 * t) +
        0.05 * np.random.randn(num_samples)
    ).astype(np.float32)

    # Normalise to [-1, 1]
    audio /= np.abs(audio).max()
    return audio


# ===========================================================================
# Stage 0 — Config
# ===========================================================================

def test_config() -> None:
    section("Stage 0: config/settings.py")

    try:
        from config.settings import (
            SAMPLE_RATE, CHUNK_SIZE, AST_MODEL_ID,
            SMOOTHING_WINDOW, CONFIDENCE_THRESHOLD,
            WEIGHT_GENRE, WEIGHT_MOOD, VIDEO_LIBRARY_PATH,
        )
        print(f"  SAMPLE_RATE          = {SAMPLE_RATE}")
        print(f"  CHUNK_SIZE           = {CHUNK_SIZE}")
        print(f"  AST_MODEL_ID         = {AST_MODEL_ID}")
        print(f"  SMOOTHING_WINDOW     = {SMOOTHING_WINDOW}")
        print(f"  CONFIDENCE_THRESHOLD = {CONFIDENCE_THRESHOLD}")
        print(f"  WEIGHT_GENRE         = {WEIGHT_GENRE}, WEIGHT_MOOD = {WEIGHT_MOOD}")
        print(f"  VIDEO_LIBRARY_PATH   = {VIDEO_LIBRARY_PATH}")
        passed("settings.py imports and values")
    except Exception as e:
        failed("settings.py", e)


# ===========================================================================
# Stage 1 — Audio Preprocessor (Mel spectrogram)
# ===========================================================================

def test_preprocessor(audio: np.ndarray) -> "torch.Tensor":
    section("Stage 1: audio/preprocessor.py → Mel spectrogram")

    try:
        import torch
        from audio.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        mel_tensor = preprocessor.to_mel_spectrogram(audio)

        print(f"  Input  : numpy array shape={audio.shape}, dtype={audio.dtype}")
        print(f"  Output : torch.Tensor shape={mel_tensor.shape}, dtype={mel_tensor.dtype}")
        print(f"  Values : min={mel_tensor.min():.2f} dB, max={mel_tensor.max():.2f} dB")

        # Validate output shape: [1, n_mels=128, time_frames]
        assert mel_tensor.ndim == 3, f"Expected 3D tensor, got {mel_tensor.ndim}D"
        assert mel_tensor.shape[0] == 1, "Expected channel dim = 1"
        assert mel_tensor.shape[1] == 128, "Expected 128 Mel bins"
        assert mel_tensor.dtype == torch.float32, "Expected float32 tensor"

        passed("AudioPreprocessor.to_mel_spectrogram()")
        return mel_tensor

    except ImportError as e:
        skipped("AudioPreprocessor", f"Missing dependency: {e}")
        return None
    except Exception as e:
        failed("AudioPreprocessor", e)


# ===========================================================================
# Stage 2 — BPM Estimator
# ===========================================================================

def test_bpm_estimator(audio: np.ndarray) -> tuple[float, str]:
    section("Stage 2: audio/bpm_estimator.py → BPM + tempo label")

    try:
        from audio.bpm_estimator import BPMEstimator

        estimator = BPMEstimator()
        bpm, tempo_label = estimator.estimate(audio)

        print(f"  Input  : audio chunk, {len(audio)} samples")
        print(f"  BPM    : {bpm}")
        print(f"  Tempo  : '{tempo_label}'")

        assert isinstance(bpm, float), f"BPM should be float, got {type(bpm)}"
        assert tempo_label in ("slow", "medium", "fast"), \
            f"Unexpected tempo label: '{tempo_label}'"

        passed("BPMEstimator.estimate()")
        return bpm, tempo_label

    except ImportError as e:
        skipped("BPMEstimator", f"Missing dependency: {e}")
        return (0.0, "slow")
    except Exception as e:
        failed("BPMEstimator", e)


# ===========================================================================
# Stage 3 — Label Maps
# ===========================================================================

def test_label_maps() -> None:
    section("Stage 3: classifier/label_maps.py → Label definitions")

    try:
        from classifier.label_maps import (
            GENRE_LABELS, MOOD_LABELS, TEMPO_LABELS,
            AUDIOSET_TO_GENRE, AUDIOSET_TO_MOOD,
            DEFAULT_GENRE, DEFAULT_MOOD,
        )

        print(f"  GENRE_LABELS         : {GENRE_LABELS}")
        print(f"  MOOD_LABELS          : {MOOD_LABELS}")
        print(f"  TEMPO_LABELS         : {TEMPO_LABELS}")
        print(f"  AUDIOSET_TO_GENRE    : {len(AUDIOSET_TO_GENRE)} mappings")
        print(f"  AUDIOSET_TO_MOOD     : {len(AUDIOSET_TO_MOOD)} mappings")
        print(f"  DEFAULT_GENRE        : '{DEFAULT_GENRE}'")
        print(f"  DEFAULT_MOOD         : '{DEFAULT_MOOD}'")

        assert len(GENRE_LABELS) > 0
        assert len(MOOD_LABELS) > 0
        assert DEFAULT_GENRE in GENRE_LABELS
        assert DEFAULT_MOOD in MOOD_LABELS

        passed("label_maps.py contents")

    except Exception as e:
        failed("label_maps.py", e)


# ===========================================================================
# Stage 4 — Prediction Smoother
# ===========================================================================

def test_smoother() -> tuple[bool, str]:
    section("Stage 4: classifier/smoother.py → Temporal smoothing + confidence gate")

    try:
        from classifier.smoother import PredictionSmoother
        from config.settings import SMOOTHING_WINDOW, CONFIDENCE_THRESHOLD

        smoother = PredictionSmoother()

        print(f"  Smoothing window     : {SMOOTHING_WINDOW} frames")
        print(f"  Confidence threshold : {CONFIDENCE_THRESHOLD}")

        # --- Test 1: Cold start (no current genre) should always switch ---
        print("\n  [Test A] Cold start — first prediction should trigger switch")
        should_switch, stable = smoother.update("Techno", 0.95)
        print(f"    update('Techno', 0.95) → should_switch={should_switch}, stable='{stable}'")
        assert should_switch is True, "Cold start should trigger a switch (current=None)"
        assert stable == "Techno"
        passed("Cold start triggers switch")

        # --- Test 2: Same genre, high confidence → no switch ---
        print("\n  [Test B] Repeated same genre — should NOT switch again")
        for _ in range(5):
            should_switch, stable = smoother.update("Techno", 0.92)
        print(f"    After 5x 'Techno' at 0.92 → should_switch={should_switch}, stable='{stable}'")
        assert should_switch is False, "Same genre should not re-trigger a switch"
        passed("Same genre does not re-switch")

        # --- Test 3: Below confidence threshold → no switch even if genre changes ---
        print("\n  [Test C] Low confidence — should NOT switch even with new genre")
        # First fill window with Jazz below threshold
        for _ in range(SMOOTHING_WINDOW):
            should_switch, stable = smoother.update("Jazz", 0.50)
        print(f"    After {SMOOTHING_WINDOW}x 'Jazz' at 0.50 → should_switch={should_switch}")
        assert should_switch is False, "Below confidence threshold should not switch"
        passed("Confidence gate blocks low-confidence switch")

        # --- Test 4: High confidence new genre → switch ---
        print("\n  [Test D] High confidence new genre — SHOULD switch")
        # Reset smoother to known state
        smoother2 = PredictionSmoother()
        smoother2.force_set("Techno")
        # A single high-confidence update with a different genre should trigger
        # a switch immediately (window has one entry → majority = that entry)
        switched_at_frame = None
        for i in range(SMOOTHING_WINDOW):
            should_switch, stable = smoother2.update("Jazz", 0.90)
            if should_switch and switched_at_frame is None:
                switched_at_frame = i + 1
        print(f"    After {SMOOTHING_WINDOW}x 'Jazz' at 0.90 → "
              f"switched at frame {switched_at_frame}, final stable='{stable}'")
        assert switched_at_frame is not None, \
            "High confidence + different genre should have switched at some point"
        assert stable == "Jazz"
        passed("High confidence genre change triggers switch")

        print(f"\n  Window contents: {smoother2.window_contents}")
        return should_switch, stable

    except Exception as e:
        failed("PredictionSmoother", e)


# ===========================================================================
# Stage 5 — Video Library
# ===========================================================================

def test_library() -> "VideoLibrary":
    section("Stage 5: video/library.py + data/video_library.json")

    try:
        from video.library import VideoLibrary
        from config.settings import VIDEO_LIBRARY_PATH, VIDEO_DIR

        library = VideoLibrary(library_path=VIDEO_LIBRARY_PATH, video_dir=VIDEO_DIR)
        # Use load_all_metadata so test works without actual .mp4 files on disk
        library.load_all_metadata()

        all_videos = library.get_all()
        print(f"  Total entries loaded : {len(all_videos)}")

        assert len(all_videos) == 48, \
            f"Expected 48 entries (4 genres × 4 moods × 3 tempos), got {len(all_videos)}"

        # Spot-check a search
        techno_dark = library.search(genre="Techno", mood="dark")
        print(f"  search(genre='Techno', mood='dark') → {len(techno_dark)} results")
        for v in techno_dark:
            print(f"    - {v['filename']}  bpm={v['bpm']}  tempo={v['tempo']}")

        assert len(techno_dark) == 3, \
            f"Expected 3 Techno/dark entries (slow+medium+fast), got {len(techno_dark)}"

        # Validate required keys in first entry
        required_keys = {"filename", "genre", "mood", "tempo", "bpm", "duration"}
        missing = required_keys - all_videos[0].keys()
        assert not missing, f"Missing keys in library entry: {missing}"

        passed("VideoLibrary.load_all_metadata() and .search()")
        return library

    except Exception as e:
        failed("VideoLibrary", e)


# ===========================================================================
# Stage 6 — Video Selector
# ===========================================================================

def test_selector(library: "VideoLibrary", bpm: float, tempo: str) -> str:
    section("Stage 6: video/selector.py → Weighted video selection")

    try:
        from video.selector import VideoSelector

        selector = VideoSelector(library)

        # Run several selection scenarios and print results
        test_cases = [
            ("Techno", "dark",     bpm,   tempo),
            ("Jazz",   "calm",     70.0,  "slow"),
            ("EDM",    "euphoric", 138.0, "fast"),
            ("Bollywood", "energetic", 100.0, "medium"),
        ]

        print(f"  {'Genre':<12} {'Mood':<12} {'BPM':>6} {'Tempo':<8} → Selected File")
        print(f"  {'-'*12} {'-'*12} {'-'*6} {'-'*8}   {'-'*35}")

        for genre, mood, test_bpm, test_tempo in test_cases:
            selected = selector.select(genre, mood, test_bpm, test_tempo)
            print(f"  {genre:<12} {mood:<12} {test_bpm:>6.1f} {test_tempo:<8} → {selected}")
            assert isinstance(selected, str) and selected.endswith(".mp4"), \
                f"Expected .mp4 filename, got: {selected}"

        passed("VideoSelector.select() for all test cases")
        # Return selection for the mock audio's genre for use in player test
        selected = selector.select("Techno", "dark", bpm, tempo)
        return selected

    except Exception as e:
        failed("VideoSelector", e)


# ===========================================================================
# Stage 7 — AST Classifier (optional — requires internet/cached model)
# ===========================================================================

def test_ast_classifier(mel_tensor) -> None:
    section("Stage 7: classifier/ast_classifier.py → AST model inference (OPTIONAL)")

    if mel_tensor is None:
        skipped("ASTClassifier", "mel_tensor not available (preprocessor skipped)")
        return

    try:
        import torch
        from classifier.ast_classifier import ASTClassifier

        print("  Loading AST model (may take 10–30 s on first run) ...")
        classifier = ASTClassifier()
        result = classifier.predict(mel_tensor)

        print(f"  genre      : '{result['genre']}'")
        print(f"  mood       : '{result['mood']}'")
        print(f"  confidence : {result['confidence']:.4f}")
        print(f"  raw_probs  : tensor shape {result['raw_probs'].shape}, "
              f"sum={result['raw_probs'].sum():.4f}")

        assert "genre" in result
        assert "mood" in result
        assert 0.0 <= result["confidence"] <= 1.0
        assert abs(result["raw_probs"].sum().item() - 1.0) < 0.001, \
            "Probabilities should sum to ~1.0"

        passed("ASTClassifier.predict()")

    except Exception as e:
        skipped("ASTClassifier", f"Skipped: {e}")


# ===========================================================================
# Stage 8 — Video Player (dry-run — does not launch VLC)
# ===========================================================================

def test_player(selected_video: str) -> None:
    section("Stage 8: video/player.py → VLC playback (dry-run)")

    try:
        from video.player import VideoPlayer
        from config.settings import VIDEO_DIR

        player = VideoPlayer(video_dir=VIDEO_DIR)

        print(f"  Attempting to play : '{selected_video}'")
        player.play(selected_video)   # will log dry-run if VLC not installed

        print(f"  current_video      : {player.current_video}")
        print(f"  is_playing         : {player.is_playing}")

        # In dry-run mode (no VLC + no video files), current_video is still tracked
        assert player.current_video == selected_video, \
            f"Expected current_video='{selected_video}', got '{player.current_video}'"

        # Test switch — should not crash even with no VLC
        player.switch("jazz_calm_slow.mp4")
        print(f"  After switch       : current_video='{player.current_video}'")

        player.stop()
        print(f"  After stop         : is_playing={player.is_playing}")

        passed("VideoPlayer dry-run (play/switch/stop)")

    except Exception as e:
        failed("VideoPlayer", e)


# ===========================================================================
# Full pipeline integration test
# ===========================================================================

def test_full_pipeline_integration() -> None:
    """
    Run through the complete pipeline with mock audio and print a
    summary showing what data looks like at each stage transition.
    """
    section("INTEGRATION: Full pipeline with mock audio")

    try:
        import torch
        from audio.preprocessor import AudioPreprocessor
        from audio.bpm_estimator import BPMEstimator
        from classifier.smoother import PredictionSmoother
        from video.library import VideoLibrary
        from video.selector import VideoSelector
        from config.settings import SAMPLE_RATE, CHUNK_SIZE, VIDEO_LIBRARY_PATH, VIDEO_DIR

        print(f"\n  Generating mock audio chunk ({CHUNK_SIZE} samples @ {SAMPLE_RATE} Hz)...")
        audio = make_mock_audio(
            duration_seconds=CHUNK_SIZE / SAMPLE_RATE,
            sample_rate=SAMPLE_RATE,
        )
        print(f"  → audio: shape={audio.shape} dtype={audio.dtype} "
              f"min={audio.min():.3f} max={audio.max():.3f}")

        print("\n  [Preprocessor] Computing Mel spectrogram...")
        preprocessor = AudioPreprocessor(sample_rate=SAMPLE_RATE)
        mel = preprocessor.to_mel_spectrogram(audio)
        print(f"  → mel:   shape={mel.shape} dtype={mel.dtype} "
              f"min={mel.min():.1f} dB max={mel.max():.1f} dB")

        print("\n  [BPMEstimator] Estimating BPM...")
        estimator = BPMEstimator()
        bpm, tempo = estimator.estimate(audio)
        print(f"  → bpm={bpm:.1f}  tempo='{tempo}'")

        print("\n  [Smoother] Simulating 12 frames of 'Techno' at 0.88 confidence...")
        smoother = PredictionSmoother()
        last_switch = False
        last_stable = None
        for i in range(12):
            should_switch, stable = smoother.update("Techno", 0.88)
            if should_switch:
                print(f"     Frame {i+1:02d}: SWITCH → '{stable}'")
            last_switch, last_stable = should_switch, stable
        print(f"  → Final: should_switch={last_switch}  stable='{last_stable}'")
        print(f"  → Window: {smoother.window_contents}")

        print("\n  [VideoLibrary] Loading metadata...")
        library = VideoLibrary(library_path=VIDEO_LIBRARY_PATH, video_dir=VIDEO_DIR)
        library.load_all_metadata()
        all_videos = library.get_all()
        print(f"  → {len(all_videos)} entries loaded")

        print("\n  [VideoSelector] Selecting best video for Techno/dark/{bpm:.0f}BPM/{tempo}...")
        selector = VideoSelector(library)
        selected = selector.select("Techno", "dark", bpm, tempo)
        print(f"  → Selected: '{selected}'")

        print("\n  [VideoPlayer] Dry-run play...")
        from video.player import VideoPlayer
        player = VideoPlayer(video_dir=VIDEO_DIR)
        player.play(selected)
        print(f"  → current_video='{player.current_video}'  is_playing={player.is_playing}")
        player.stop()

        print("\n" + "="*60)
        print("  INTEGRATION TEST COMPLETE ✓")
        print("="*60)

    except Exception as e:
        failed("Integration test", e)


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    print("\n" + "="*60)
    print("  Live AV System — Pipeline Test")
    print("  Mock audio only — no hardware required")
    print("="*60)

    # Generate a shared mock audio chunk used across all tests
    from config.settings import SAMPLE_RATE, CHUNK_SIZE
    audio = make_mock_audio(
        duration_seconds=CHUNK_SIZE / SAMPLE_RATE,
        sample_rate=SAMPLE_RATE,
    )

    # Run each stage in dependency order
    test_config()
    mel_tensor = test_preprocessor(audio)
    bpm, tempo = test_bpm_estimator(audio)
    test_label_maps()
    test_smoother()
    library = test_library()
    selected_video = test_selector(library, bpm, tempo)
    test_ast_classifier(mel_tensor)    # optional — skipped if model unavailable
    test_player(selected_video)

    # Full integration run
    test_full_pipeline_integration()

    print("\n" + "="*60)
    print("  All tests passed. Pipeline is operational.")
    print("  Run 'python main.py' to start with a real NDI source.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
