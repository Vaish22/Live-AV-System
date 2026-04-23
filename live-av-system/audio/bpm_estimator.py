"""
audio/bpm_estimator.py
----------------------
Estimates the BPM (beats per minute) of an audio chunk and classifies it
into a human-readable tempo label: "slow", "medium", or "fast".

Why BPM estimation matters here:
  The AST classifier tells us genre and mood, but not rhythmic energy.
  Knowing whether the current music is slow/medium/fast lets the video
  selector pick a clip whose pacing matches the live audio — a slow jazz
  solo shouldn't trigger the same visuals as a 140 BPM techno drop.
"""

import logging
from collections import deque

import librosa
import numpy as np

from config.settings import BPM_SLOW_MAX, BPM_MEDIUM_MAX, SAMPLE_RATE

logger = logging.getLogger(__name__)

# Silence detection threshold: chunks whose RMS energy falls below this
# are considered silent — librosa may hallucinate BPM on silence/pure noise.
_SILENCE_RMS_THRESHOLD = 0.01

# Rolling buffer size for BPM: keep the last 4 s of audio so beat_track
# always has enough signal even when CHUNK_DURATION is as short as 0.5 s.
# 4 s at 16 kHz = 64 000 samples.
_BPM_WINDOW_SECONDS = 4
_BPM_WINDOW_SAMPLES = int(SAMPLE_RATE * _BPM_WINDOW_SECONDS)


class BPMEstimator:
    """
    Estimates BPM and tempo label from a raw audio numpy array.

    Uses librosa's beat tracking algorithm, which applies onset detection
    followed by dynamic programming to find the most consistent inter-beat
    interval in the signal.

    Design note: We run this in a separate thread in main.py because
    librosa's beat_track can take 50–150 ms depending on chunk length.
    This keeps the main classifier pipeline unblocked.

    Rolling buffer: with short CHUNK_DURATION (e.g. 0.5 s) individual chunks
    are too short for reliable BPM. The estimator accumulates the last 4 s of
    audio in a deque and runs beat_track on the full window each call.
    """

    def __init__(self) -> None:
        # Flat deque acting as a ring buffer of raw samples.
        # maxlen enforces the 4 s window automatically.
        self._ring: deque[float] = deque(maxlen=_BPM_WINDOW_SAMPLES)
        self._last_bpm: float = 0.0
        self._last_tempo: str = "slow"

    def estimate(self, audio: np.ndarray) -> tuple[float, str]:
        """
        Estimate BPM and categorise tempo from a mono audio chunk.

        Parameters
        ----------
        audio : np.ndarray
            1-D float32 array of audio samples, normalised to [-1.0, 1.0].
            Should be at least 1 second of audio for reliable BPM estimation.

        Returns
        -------
        tuple[float, str]
            (bpm, tempo_label) where:
              - bpm is rounded to 1 decimal place
              - tempo_label is one of "slow", "medium", "fast"

        Notes
        -----
        Edge cases handled:
          - Silent audio   → returns (0.0, "slow") with a warning
          - Very short clip → librosa may return unreliable BPM; we clamp it
          - Pure noise     → beat_track returns an estimate; we accept it but
                             the smoother will filter out flickery predictions
        """
        # --- Accumulate into rolling window ---
        self._ring.extend(audio.tolist())
        window = np.array(self._ring, dtype=np.float32)

        # --- Edge case: silence detection ---
        rms = float(np.sqrt(np.mean(window ** 2)))
        if rms < _SILENCE_RMS_THRESHOLD:
            logger.debug("BPM estimation skipped — silence detected (RMS=%.4f)", rms)
            return (0.0, "slow")

        # --- Need at least 1 s of audio before attempting estimation ---
        if len(window) < SAMPLE_RATE:
            logger.debug("BPM buffer filling (%d/%d samples)", len(window), SAMPLE_RATE)
            return (self._last_bpm, self._last_tempo)

        try:
            # Run beat_track on the full rolling window (up to 4 s).
            tempo, _ = librosa.beat.beat_track(y=window, sr=SAMPLE_RATE)

            # librosa may return a 0-d numpy array; convert to plain float
            bpm = float(np.atleast_1d(tempo)[0])
            bpm = round(bpm, 1)

            # Clamp to a musically sensible range: 40–220 BPM.
            # Values outside this almost always indicate estimation failure.
            if not (40.0 <= bpm <= 220.0):
                logger.warning(
                    "BPM %.1f outside plausible range [40, 220] — clamping", bpm
                )
                bpm = float(np.clip(bpm, 40.0, 220.0))

        except Exception as exc:
            logger.error("BPM estimation failed: %s", exc, exc_info=True)
            return (self._last_bpm, self._last_tempo)

        tempo_label = self._classify_tempo(bpm)
        self._last_bpm   = bpm
        self._last_tempo = tempo_label

        logger.debug("BPM estimate: %.1f BPM → tempo label: '%s'", bpm, tempo_label)
        return (bpm, tempo_label)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_tempo(bpm: float) -> str:
        """
        Map a BPM value to one of three tempo labels using thresholds
        defined in config/settings.py.

        Thresholds:
          bpm <= BPM_SLOW_MAX (90)   → "slow"
          bpm <= BPM_MEDIUM_MAX (120) → "medium"
          bpm >  BPM_MEDIUM_MAX       → "fast"
        """
        if bpm <= BPM_SLOW_MAX:
            return "slow"
        elif bpm <= BPM_MEDIUM_MAX:
            return "medium"
        else:
            return "fast"
