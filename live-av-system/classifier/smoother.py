"""
classifier/smoother.py
----------------------
Implements temporal smoothing and confidence gating on top of the raw
per-frame classifier predictions.

Why temporal smoothing?
  The AST classifier runs on 2-second audio chunks and can produce a
  different genre prediction on every frame. Without smoothing, the video
  selector would switch videos every few seconds — visible as an annoying
  "flickering" effect during live performance. By taking a majority vote
  over the last N predictions, we require the model to *consistently* see
  a genre before we act on it. Typical live music transitions are 4–16
  bars long, so a 10-frame (~20 s) window catches genuine transitions
  while ignoring momentary classification noise.

Why confidence gating?
  Even after smoothing, a new "stable" genre might not be confidently
  predicted — the model could be equally split between two genres. The
  confidence gate adds a second filter: we only switch videos when the
  classifier is strongly confident (>= CONFIDENCE_THRESHOLD). This
  prevents switches on ambiguous audio like applause, silence between
  songs, or heavily reverbed intros.

What if all N predictions are different?
  The majority vote returns whichever label appears most often. If every
  prediction is different (N=10 all unique is impossible with 4 genres,
  but 2–3 way ties are common), `collections.Counter.most_common(1)` picks
  the *first* tied winner in insertion order. This is deterministic — no
  random behaviour in the smoother itself.
"""

import logging
from collections import Counter, deque
from typing import Optional

from config.settings import SMOOTHING_WINDOW, CONFIDENCE_THRESHOLD

logger = logging.getLogger(__name__)


class PredictionSmoother:
    """
    Applies temporal smoothing (rolling majority vote) and a confidence
    gate to the raw per-frame classifier outputs.

    State machine:
      - Maintains a deque of the last SMOOTHING_WINDOW genre predictions.
      - Tracks the genre that is *currently playing* on screen.
      - Only signals a switch when both conditions are met:
          1. The smoothed (majority-vote) genre differs from current.
          2. The latest confidence score >= CONFIDENCE_THRESHOLD.

    Parameters
    ----------
    None — all thresholds come from config/settings.py.
    """

    def __init__(self) -> None:
        # Rolling window of raw genre predictions (strings).
        # maxlen enforces the sliding window automatically — oldest entries
        # are discarded once the deque reaches SMOOTHING_WINDOW entries.
        self._window: deque[str] = deque(maxlen=SMOOTHING_WINDOW)

        # The genre label of the video currently playing.
        # None means no video has been selected yet (startup state).
        self._current_genre: Optional[str] = None

        logger.debug(
            "PredictionSmoother initialised: window=%d, confidence_threshold=%.2f",
            SMOOTHING_WINDOW,
            CONFIDENCE_THRESHOLD,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, genre: str, confidence: float) -> tuple[bool, str]:
        """
        Accept a new prediction and decide whether a video switch is needed.

        Parameters
        ----------
        genre : str
            Raw genre label from the classifier (e.g. "Techno").
        confidence : float
            Softmax confidence for the predicted genre, in [0.0, 1.0].

        Returns
        -------
        tuple[bool, str]
            (should_switch, stable_genre) where:
              - should_switch is True only when BOTH gate conditions are met.
              - stable_genre is the majority-vote result from the window
                (always returned so callers can log it regardless).

        Examples
        --------
        >>> smoother = PredictionSmoother()
        >>> should_switch, stable = smoother.update("Techno", 0.92)
        # First call — window has 1 entry, stable = "Techno"
        # should_switch = True because current_genre is None (cold start)
        """
        # --- Step 1: Add the new prediction to the rolling window ---
        self._window.append(genre)

        # --- Step 2: Majority vote over the window ---
        # Counter.most_common(1) returns [(label, count)] sorted by count desc.
        # We take the label part [0][0].
        stable_genre = Counter(self._window).most_common(1)[0][0]

        # --- Step 3: Evaluate gate conditions ---
        # Condition A: The smoothed prediction differs from what is playing.
        genre_changed = stable_genre != self._current_genre

        # Condition B: The classifier is confident enough to trust.
        confident_enough = confidence >= CONFIDENCE_THRESHOLD

        should_switch = genre_changed and confident_enough

        # Log detailed state at DEBUG level (not every frame at INFO — too noisy)
        logger.debug(
            "Smoother update | raw='%s' conf=%.3f | stable='%s' current='%s' | "
            "genre_changed=%s confident=%s → switch=%s",
            genre, confidence,
            stable_genre, self._current_genre,
            genre_changed, confident_enough, should_switch,
        )

        # --- Step 4: Update internal state if we're switching ---
        if should_switch:
            logger.info(
                "Genre switch signalled: '%s' → '%s' (confidence=%.3f)",
                self._current_genre, stable_genre, confidence,
            )
            self._current_genre = stable_genre

        return (should_switch, stable_genre)

    def force_set(self, genre: str) -> None:
        """
        Forcibly set the current genre without going through the gate.
        Useful for initialisation and testing.

        Parameters
        ----------
        genre : str
            The genre to set as currently playing.
        """
        self._current_genre = genre
        logger.debug("PredictionSmoother.force_set: current_genre='%s'", genre)

    # ------------------------------------------------------------------
    # Properties (read-only state inspection)
    # ------------------------------------------------------------------

    @property
    def current_genre(self) -> Optional[str]:
        """The genre label of the video currently playing, or None at startup."""
        return self._current_genre

    @property
    def window_contents(self) -> list[str]:
        """A copy of the current rolling window contents (oldest → newest)."""
        return list(self._window)
