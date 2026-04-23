"""
video/player.py
---------------
Tracks the currently selected video file and signals the dashboard to play it
via WebSocket. The HTML5 <video> element in the browser handles actual playback.

The VLC subprocess approach has been replaced: video files are served as static
files by the FastAPI dashboard server at /videos/<filename>, and the browser
plays them directly using the HTML5 <video> tag with autoplay + loop.

Public interface is unchanged from the VLC version so main.py needs no edits:
  player.switch(filename)  — signal a video change
  player.stop()            — clear current video
  player.current_video     — currently loaded filename
  player.is_playing        — True if a video is loaded
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class VideoPlayer:
    """
    Tracks the currently selected video and exposes it for the dashboard
    broadcaster to include in each WebSocket frame.

    Parameters
    ----------
    video_dir : str
        Directory containing the .mp4 video files (kept for interface
        compatibility — not used for playback now that the browser serves them).
    """

    def __init__(self, video_dir: str) -> None:
        self._video_dir = video_dir
        self._current_video: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def play(self, filename: str) -> None:
        """
        Record that this video should be playing.
        The dashboard broadcaster picks up current_video each frame and
        sends it to the browser, which updates the <video> src.
        """
        self._current_video = filename
        logger.info("VideoPlayer: now playing '%s'", filename)

    def stop(self) -> None:
        """Clear the currently tracked video."""
        if self._current_video:
            logger.info("VideoPlayer: stopped '%s'", self._current_video)
        self._current_video = None

    def switch(self, filename: str) -> None:
        """Switch to a different video (no-op if already current)."""
        if filename == self._current_video:
            logger.debug("VideoPlayer.switch: '%s' already playing", filename)
            return
        logger.info("VideoPlayer: switching '%s' → '%s'", self._current_video, filename)
        self.play(filename)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_playing(self) -> bool:
        return self._current_video is not None

    @property
    def current_video(self) -> Optional[str]:
        return self._current_video
