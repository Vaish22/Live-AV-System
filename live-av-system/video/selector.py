"""
video/selector.py
-----------------
Selects the best matching video from the library given the current
audio classification output (genre, mood, BPM, tempo).

Selection algorithm: weighted metadata scoring
  Each video in the library receives a score based on how well it matches
  the current audio. Weights are configured in config/settings.py:
    - Genre match:     4 points  (most important — determines visual style)
    - Mood match:      3 points  (second — determines emotional tone)
    - Tempo match:     2 points  (third — determines pacing/energy)
    - BPM proximity:  1 point   (fine-grained — within ±BPM_TOLERANCE)

  The video with the highest total score wins. Ties are broken randomly
  to add variety (same song section should not always show the same clip).
"""

import logging
import random
from typing import Optional

from config.settings import (
    WEIGHT_GENRE,
    WEIGHT_MOOD,
    WEIGHT_TEMPO,
    WEIGHT_BPM_RANGE,
    BPM_TOLERANCE,
)
from video.library import VideoLibrary

logger = logging.getLogger(__name__)


class VideoSelector:
    """
    Selects the best matching video filename from a VideoLibrary using
    weighted metadata scoring.

    Parameters
    ----------
    library : VideoLibrary
        A loaded VideoLibrary instance. The library must have been
        initialised with load() or load_all_metadata() before use.
    """

    def __init__(self, library: VideoLibrary) -> None:
        self._library = library

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select(
        self,
        genre: str,
        mood: str,
        bpm: float,
        tempo: str,
    ) -> str:
        """
        Select the best matching video filename for the current audio state.

        This method ALWAYS returns a filename — it never returns None.
        If the library is empty (which should never happen in production),
        it raises RuntimeError with a clear message.

        Parameters
        ----------
        genre : str
            Predicted genre label, e.g. "Techno".
        mood : str
            Predicted mood label, e.g. "dark".
        bpm : float
            Estimated BPM of the current audio, e.g. 138.5.
        tempo : str
            Tempo category: "slow", "medium", or "fast".

        Returns
        -------
        str
            Filename of the selected video (e.g. "techno_dark_fast.mp4").

        Raises
        ------
        RuntimeError
            If the library contains no videos at all.
        """
        all_videos = self._library.get_all()

        if not all_videos:
            raise RuntimeError(
                "VideoLibrary is empty — cannot select a video. "
                "Ensure video_library.json exists and at least one video file is present."
            )

        # Score every video in the library
        scored: list[tuple[int, dict]] = []
        for video in all_videos:
            score = self._score_video(video, genre, mood, bpm, tempo)
            scored.append((score, video))

        # Find the maximum score
        max_score = max(s for s, _ in scored)

        # Collect all videos that share the top score (tie-breaking pool)
        top_videos = [v for s, v in scored if s == max_score]

        # Random choice among tied winners adds variety
        selected = random.choice(top_videos)

        logger.info(
            "VideoSelector: selected '%s' (score=%d/%d) for "
            "genre='%s' mood='%s' bpm=%.1f tempo='%s' | %d/%d tied at top score",
            selected["filename"],
            max_score,
            WEIGHT_GENRE + WEIGHT_MOOD + WEIGHT_TEMPO + WEIGHT_BPM_RANGE,
            genre, mood, bpm, tempo,
            len(top_videos), len(all_videos),
        )

        return selected["filename"]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _score_video(
        self,
        video: dict,
        genre: str,
        mood: str,
        bpm: float,
        tempo: str,
    ) -> int:
        """
        Compute the weighted match score for a single video entry.

        Parameters
        ----------
        video : dict
            A single entry from video_library.json.
        genre, mood, bpm, tempo : current audio classification values.

        Returns
        -------
        int
            Total weighted score. Maximum possible = sum of all weights
            = WEIGHT_GENRE + WEIGHT_MOOD + WEIGHT_TEMPO + WEIGHT_BPM_RANGE.
        """
        score = 0

        # Genre match: most important signal — controls overall visual style
        if video.get("genre", "").lower() == genre.lower():
            score += WEIGHT_GENRE

        # Mood match: second most important — controls emotional register
        if video.get("mood", "").lower() == mood.lower():
            score += WEIGHT_MOOD

        # Tempo match: categorical — "slow" / "medium" / "fast"
        if video.get("tempo", "").lower() == tempo.lower():
            score += WEIGHT_TEMPO

        # BPM proximity: fine-grained numeric comparison within ±BPM_TOLERANCE
        video_bpm = video.get("bpm", 0)
        if bpm > 0 and abs(video_bpm - bpm) <= BPM_TOLERANCE:
            score += WEIGHT_BPM_RANGE

        return score
