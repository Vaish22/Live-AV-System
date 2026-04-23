"""
video/library.py
----------------
Loads and manages the video metadata library from a JSON file.

The library is a flat list of video entries, each describing a pre-generated
.mp4 file with its genre, mood, tempo, and BPM metadata. This class is the
single point of access for all video metadata — no other module reads the
JSON directly.

Design note: We load the entire library into memory at startup. The library
is expected to contain O(100s) of entries — small enough to hold in RAM and
fast to search without indexing.
"""

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


class VideoLibrary:
    """
    In-memory store for video metadata, loaded once from a JSON file.

    The JSON file is a list of objects, each with the shape:
      {
        "filename": "techno_dark_slow.mp4",
        "genre":    "Techno",
        "mood":     "dark",
        "tempo":    "slow",
        "bpm":      145,
        "duration": 20,
        "source_prompt": "..."
      }

    Parameters
    ----------
    library_path : str
        Path to the video_library.json file.
    video_dir : str
        Directory where the actual .mp4 files live. Used to validate that
        referenced files exist on disk.
    """

    def __init__(self, library_path: str, video_dir: str) -> None:
        self._library_path = library_path
        self._video_dir = video_dir
        self._videos: list[dict] = []   # populated by load()
        self._loaded = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Read video_library.json into memory and validate file existence.

        Call this once at startup before any search/get operations.
        Missing video files are logged as warnings — they are excluded from
        the loaded library so the selector never tries to play a missing file.

        Raises
        ------
        FileNotFoundError
            If the JSON metadata file itself does not exist.
        json.JSONDecodeError
            If the JSON file is malformed.
        """
        if not os.path.exists(self._library_path):
            raise FileNotFoundError(
                f"Video library JSON not found at: {self._library_path}"
            )

        with open(self._library_path, "r", encoding="utf-8") as f:
            raw_entries: list[dict] = json.load(f)

        logger.info(
            "Loaded %d raw entries from %s", len(raw_entries), self._library_path
        )

        # Validate that each referenced video file exists on disk.
        # We keep valid entries and warn about missing ones — the show must go on.
        validated: list[dict] = []
        missing_count = 0

        for entry in raw_entries:
            filename = entry.get("filename", "")
            full_path = os.path.join(self._video_dir, filename)

            if not os.path.isfile(full_path):
                # File missing — log a warning but do NOT crash.
                # During development, video files may not yet exist.
                logger.warning(
                    "Video file not found on disk (will be excluded): %s", full_path
                )
                missing_count += 1
            else:
                validated.append(entry)

        self._videos = validated
        self._loaded = True

        logger.info(
            "VideoLibrary ready: %d valid entries (%d missing on disk)",
            len(self._videos), missing_count,
        )

    def load_all_metadata(self) -> None:
        """
        Like load(), but keeps ALL metadata entries even if the video files
        are not present on disk. Useful for testing and library inspection
        without needing actual video files.
        """
        if not os.path.exists(self._library_path):
            raise FileNotFoundError(
                f"Video library JSON not found at: {self._library_path}"
            )

        with open(self._library_path, "r", encoding="utf-8") as f:
            self._videos = json.load(f)

        self._loaded = True
        logger.info(
            "VideoLibrary loaded (metadata-only, no disk validation): %d entries",
            len(self._videos),
        )

    def get_all(self) -> list[dict]:
        """
        Return all loaded video entries.

        Returns
        -------
        list[dict]
            Shallow copy of the full video list so callers cannot mutate
            internal state.
        """
        self._assert_loaded()
        return list(self._videos)

    def search(
        self,
        genre: Optional[str] = None,
        mood: Optional[str] = None,
        tempo: Optional[str] = None,
    ) -> list[dict]:
        """
        Filter videos by any combination of metadata fields.

        All supplied parameters are applied as AND conditions. Omitted
        parameters are treated as wildcards (match everything).

        Parameters
        ----------
        genre : str, optional
            e.g. "Techno", "Jazz"
        mood : str, optional
            e.g. "dark", "euphoric"
        tempo : str, optional
            e.g. "slow", "fast"

        Returns
        -------
        list[dict]
            All entries that match ALL supplied filters. Empty list if none match.
        """
        self._assert_loaded()

        results = self._videos

        # Apply each filter only if the caller supplied a value.
        # Case-insensitive comparison guards against JSON capitalisation issues.
        if genre is not None:
            results = [v for v in results if v.get("genre", "").lower() == genre.lower()]
        if mood is not None:
            results = [v for v in results if v.get("mood", "").lower() == mood.lower()]
        if tempo is not None:
            results = [v for v in results if v.get("tempo", "").lower() == tempo.lower()]

        logger.debug(
            "VideoLibrary.search(genre=%r, mood=%r, tempo=%r) → %d results",
            genre, mood, tempo, len(results),
        )
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _assert_loaded(self) -> None:
        """Raise a clear error if load() was not called before querying."""
        if not self._loaded:
            raise RuntimeError(
                "VideoLibrary has not been loaded. Call load() or "
                "load_all_metadata() before querying."
            )
