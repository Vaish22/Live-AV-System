"""
Live AV System — Main Entry Point
===================================

Pipeline:
NDI Audio Stream
    → AudioPreprocessor (Mel spectrogram)
    → BPMEstimator (parallel thread)
    → ASTClassifier (genre + mood + confidence)
    → PredictionSmoother (temporal smoothing + confidence gate)
    → VideoSelector (weighted metadata matching)
    → VideoPlayer (VLC playback)

Usage:
    python main.py                   # connect to any NDI source on network
    python main.py --mock            # use mock sine wave (no hardware needed)
    python main.py --source "OBS"    # connect to NDI source named "OBS"

Environment variables (see .env.example):
    NDI_SOURCE_NAME   — NDI source name override
    LOG_LEVEL         — DEBUG / INFO / WARNING (default: INFO)
"""

import argparse
import logging
import os
import threading
import time
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv

# Load .env file if present (before importing settings)
load_dotenv()

from config.settings import (
    SAMPLE_RATE,
    CHUNK_SIZE,
    VIDEO_LIBRARY_PATH,
    VIDEO_DIR,
)
from audio.ndi_receiver import NDIReceiver
from audio.preprocessor import AudioPreprocessor
from audio.bpm_estimator import BPMEstimator
from classifier.ast_classifier import ASTClassifier
from classifier.smoother import PredictionSmoother
from video.library import VideoLibrary
from video.selector import VideoSelector
from video.player import VideoPlayer
from dashboard.server import DashboardBroadcaster, set_seek_callback

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Shared BPM state for the parallel BPM thread
# ---------------------------------------------------------------------------
class _BPMState:
    """Thread-safe container for the most recent BPM estimate."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.bpm: float = 0.0
        self.tempo: str = "slow"

    def update(self, bpm: float, tempo: str) -> None:
        with self._lock:
            self.bpm = bpm
            self.tempo = tempo

    def read(self) -> tuple[float, str]:
        with self._lock:
            return (self.bpm, self.tempo)


def _bpm_worker(audio_chunk, estimator: BPMEstimator, state: _BPMState) -> None:
    """
    Runs in a background thread — estimates BPM from the current audio chunk
    and updates the shared BPM state.

    Running BPM estimation in parallel with the AST classifier means the
    main loop does not have to wait for both operations sequentially.
    Typical combined savings: ~50–100 ms per chunk.
    """
    bpm, tempo = estimator.estimate(audio_chunk)
    state.update(bpm, tempo)


# ---------------------------------------------------------------------------
# Main pipeline loop
# ---------------------------------------------------------------------------

def main(source_name: Optional[str] = None, use_mock: bool = False) -> None:
    """
    Initialise all pipeline components and run the main processing loop.

    Parameters
    ----------
    source_name : str, optional
        NDI source name. If None, auto-discovers first available source.
    use_mock : bool
        If True, force mock audio mode (no NDI hardware required).
    """
    logger.info("=" * 60)
    logger.info("  Live AV System starting up")
    logger.info("  %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Initialise all components (startup, not per-frame)
    # ------------------------------------------------------------------

    logger.info("Initialising AudioPreprocessor ...")
    preprocessor = AudioPreprocessor(sample_rate=SAMPLE_RATE)

    logger.info("Initialising BPMEstimator ...")
    bpm_estimator = BPMEstimator()
    bpm_state = _BPMState()

    logger.info("Initialising ASTClassifier (loading model weights) ...")
    classifier = ASTClassifier()

    logger.info("Initialising PredictionSmoother ...")
    smoother = PredictionSmoother()

    logger.info("Loading VideoLibrary from %s ...", VIDEO_LIBRARY_PATH)
    library = VideoLibrary(library_path=VIDEO_LIBRARY_PATH, video_dir=VIDEO_DIR)
    library.load()
    num_valid = len(library.get_all())
    if num_valid == 0:
        # No video files on disk yet (e.g. mock/dev mode before videos are generated).
        # Fall back to metadata-only mode so the selector can still run dry.
        logger.warning(
            "No video files found on disk — falling back to metadata-only mode. "
            "Place .mp4 files in %s to enable real playback.", VIDEO_DIR
        )
        library.load_all_metadata()
    logger.info("VideoLibrary loaded: %d videos available", len(library.get_all()))

    logger.info("Initialising VideoSelector ...")
    selector = VideoSelector(library)

    logger.info("Initialising VideoPlayer ...")
    player = VideoPlayer(video_dir=VIDEO_DIR)

    logger.info("Starting dashboard server on http://0.0.0.0:8080 ...")
    broadcaster = DashboardBroadcaster(host="0.0.0.0", port=8080)
    broadcaster.start()

    # If CLI or env says mock, override source to force mock in NDIReceiver
    env_source = os.environ.get("NDI_SOURCE_NAME", source_name)
    receiver = NDIReceiver(source_name=env_source)

    if use_mock:
        # Bypass NDI connection — directly use mock audio stream
        receiver._use_mock = True
        logger.info("Mock audio mode enabled — using synthetic sine wave input")
    else:
        logger.info("Connecting to NDI source: %s", env_source or "(auto-discover)")
        receiver.connect()

    # Wire up seek: browser → WebSocket → server → receiver._mock_pos
    set_seek_callback(receiver.seek)

    logger.info("All components ready. Starting main loop. Press Ctrl+C to stop.")
    logger.info("-" * 60)

    # ------------------------------------------------------------------
    # Main processing loop
    # ------------------------------------------------------------------
    frame_count = 0

    try:
        for audio_chunk in receiver.stream_chunks():
            frame_start = time.monotonic()
            frame_count += 1

            # ----------------------------------------------------------
            # Step 1: Kick off BPM estimation in a background thread
            # (non-blocking — result will be ready by the time we need it)
            # ----------------------------------------------------------
            bpm_thread = threading.Thread(
                target=_bpm_worker,
                args=(audio_chunk, bpm_estimator, bpm_state),
                daemon=True,   # daemon thread exits when main thread exits
                name="bpm-worker",
            )
            bpm_thread.start()

            # ----------------------------------------------------------
            # Step 2: Convert raw audio → Mel spectrogram
            # (runs on main thread while BPM runs in background)
            # ----------------------------------------------------------
            try:
                mel_tensor = preprocessor.to_mel_spectrogram(audio_chunk)
            except Exception as exc:
                logger.error("Preprocessor error on frame %d: %s", frame_count, exc)
                continue

            # ----------------------------------------------------------
            # Step 3: Run genre classifier on the raw audio chunk
            # The HuBERT model takes raw waveform directly — no mel needed.
            # mel_tensor is still computed (Step 2) for potential visualisation
            # or future use, but classification now uses audio_chunk.
            # ----------------------------------------------------------
            try:
                result = classifier.predict(audio_chunk)
                genre = result["genre"]
                mood = result["mood"]
                confidence = result["confidence"]
            except Exception as exc:
                logger.error("Classifier error on frame %d: %s", frame_count, exc)
                continue

            # ----------------------------------------------------------
            # Step 4: Wait for BPM thread to finish (it's usually done by now)
            # ----------------------------------------------------------
            bpm_thread.join(timeout=0.5)   # at most 500 ms wait
            bpm, tempo = bpm_state.read()

            # ----------------------------------------------------------
            # Step 5: Temporal smoothing + confidence gate
            # ----------------------------------------------------------
            should_switch, stable_genre = smoother.update(genre, confidence)

            # ----------------------------------------------------------
            # Step 6: If switch signalled → select and play new video
            # ----------------------------------------------------------
            if should_switch:
                try:
                    selected_file = selector.select(stable_genre, mood, bpm, tempo)
                    player.switch(selected_file)
                    logger.info(
                        "▶ [Frame %04d] SWITCH → '%s' | genre='%s' mood='%s' "
                        "bpm=%.1f tempo='%s' conf=%.3f",
                        frame_count, selected_file,
                        stable_genre, mood, bpm, tempo, confidence,
                    )
                except Exception as exc:
                    logger.error("Video switch failed on frame %d: %s", frame_count, exc)

            # ----------------------------------------------------------
            # Step 7: Broadcast to dashboard (non-blocking)
            # ----------------------------------------------------------
            # Downsample mel spectrogram to ~64 rows × 100 cols for the browser
            try:
                mel_np = mel_tensor.numpy()   # shape: (n_mels, time_frames)
                step_r = max(1, mel_np.shape[0] // 64)
                step_c = max(1, mel_np.shape[1] // 100)
                mel_rows = mel_np[::step_r, ::step_c].tolist()
            except Exception:
                mel_rows = []

            broadcaster.broadcast({
                "mel_rows":        mel_rows,
                "genre":           genre,
                "mood":            mood,
                "confidence":      confidence,
                "gtzan_label":     result.get("gtzan_label", "?"),
                "bpm":             bpm,
                "tempo":           tempo,
                "stable_genre":    stable_genre,
                "smoothing_window": smoother.window_contents,
                "current_video":   player.current_video,
                "switched":        should_switch,
                "timestamp":       datetime.now().isoformat(),
                "song_position":   receiver.song_position,
                "song_duration":   receiver.song_duration,
                "frame":           frame_count,
                "status": {
                    "running":    True,
                    "ndi":        not receiver._use_mock,
                    "classifier": True,
                    "vlc":        player.current_video is not None,
                    "bpm":        bpm > 0,
                },
            })

            # ----------------------------------------------------------
            # Step 8: Per-frame status log (DEBUG level — not every frame at INFO)
            # ----------------------------------------------------------
            frame_duration = time.monotonic() - frame_start
            logger.debug(
                "[Frame %04d] gtzan='%s' → genre='%s'(%s) mood='%s' conf=%.3f "
                "bpm=%.1f tempo='%s' playing='%s' Δt=%.0fms",
                frame_count,
                result.get("gtzan_label", "?"),
                genre, stable_genre,
                mood,
                confidence,
                bpm, tempo,
                player.current_video,
                frame_duration * 1000,
            )

    except KeyboardInterrupt:
        logger.info("\nKeyboardInterrupt received — shutting down gracefully ...")

    else:
        # for-loop ended naturally (mock stream returned None at end of song)
        logger.info("End of audio stream — pipeline finished after %d frames.", frame_count)

    finally:
        # ------------------------------------------------------------------
        # Graceful shutdown — always runs even on exception
        # ------------------------------------------------------------------
        logger.info("Stopping video player ...")
        player.stop()

        logger.info("Live AV System stopped. Processed %d frames.", frame_count)
        logger.info("=" * 60)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Live Audio-Visual Performance System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        metavar="NDI_SOURCE_NAME",
        default=None,
        help="Name of the NDI source to connect to (default: auto-discover)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Use mock sine wave audio instead of real NDI stream",
    )

    args = parser.parse_args()
    main(source_name=args.source, use_mock=args.mock)
