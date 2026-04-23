"""
audio/ndi_receiver.py
---------------------
Captures a live audio stream from an NDI (Network Device Interface) source
on the local network and yields fixed-size audio chunks for processing.

What is NDI?
  NDI is a royalty-free protocol by NewTek/Vizrt for sending
  broadcast-quality audio and video over a standard IP network.
  It is widely used in live A/V production — mixers, cameras, and
  software like OBS, vMix, and Resolume broadcast NDI streams.

Why NDI for this system?
  A live music performance typically runs audio through a mixing desk that
  can output an NDI stream. This lets us tap the live mix without any
  additional audio interface or physical cable — just the local network.

Fallback mode:
  If no NDI source is found or ndi-python is not installed, the receiver
  falls back to a mock sine wave generator. This allows the full pipeline
  to be tested without any NDI hardware.
"""

import logging
import os
import time
from typing import Generator, Optional

import librosa
import numpy as np

from config.settings import SAMPLE_RATE, CHUNK_SIZE, CHUNK_DURATION

logger = logging.getLogger(__name__)

# Number of seconds to wait before retrying a failed NDI connection
_RETRY_DELAY_SECONDS = 3
_MAX_RETRIES = 5


class NDIReceiver:
    """
    Connects to an NDI audio source and yields fixed-size audio chunks
    as numpy float32 arrays normalised to [-1.0, 1.0].

    If NDI is unavailable (library not installed or no source found),
    it falls back to a mock sine wave generator so the pipeline can
    continue running for testing and development.

    Parameters
    ----------
    source_name : str, optional
        The exact name of the NDI source to connect to (as it appears in
        NDI discovery). If None, the receiver auto-selects the first
        available source on the network.
    """

    # Path to the MP3 used in mock mode — relative to project root
    MOCK_AUDIO_PATH = "test_song.mp3"

    def __init__(self, source_name: Optional[str] = None) -> None:
        self._source_name = source_name
        self._receiver = None      # NDI receiver handle
        self._connected = False
        self._use_mock = False     # set to True if NDI unavailable
        self._buffer = np.array([], dtype=np.float32)  # partial-chunk accumulator

        # Mock audio state — loaded lazily on first call to _mock_chunk()
        self._mock_audio: Optional[np.ndarray] = None  # full song as float32 mono
        self._mock_pos: int = 0                         # current read position (samples)
        self._mock_done: bool = False                   # True once the song has ended

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """
        Attempt to connect to an NDI source.

        Tries up to _MAX_RETRIES times with _RETRY_DELAY_SECONDS between
        attempts. If all attempts fail, falls back to mock mode.
        """
        # First check if ndi-python is installed at all
        try:
            import NDIlib as ndi
        except ImportError:
            logger.warning(
                "ndi-python not installed. Falling back to mock sine wave generator."
            )
            self._use_mock = True
            return

        # Initialise the NDI library
        if not ndi.initialize():
            logger.error("NDI library failed to initialise. Using mock fallback.")
            self._use_mock = True
            return

        for attempt in range(1, _MAX_RETRIES + 1):
            logger.info("NDI connection attempt %d/%d ...", attempt, _MAX_RETRIES)
            source = self._find_source(ndi)

            if source is None:
                logger.warning(
                    "No NDI sources found (attempt %d). Retrying in %ds ...",
                    attempt, _RETRY_DELAY_SECONDS,
                )
                time.sleep(_RETRY_DELAY_SECONDS)
                continue

            # Create a receiver for this source
            recv_create = ndi.RecvCreateV3()
            recv_create.color_format = ndi.RECV_COLOR_FORMAT_BEST
            recv_create.bandwidth = ndi.RECV_BANDWIDTH_AUDIO_ONLY  # audio-only mode

            self._receiver = ndi.recv_create_v3(recv_create)
            if self._receiver is None:
                logger.error("Failed to create NDI receiver handle.")
                self._use_mock = True
                return

            ndi.recv_connect(self._receiver, source)
            self._connected = True
            logger.info("Connected to NDI source: %s", source.ndi_name)
            return

        # All retries exhausted — fall back to mock
        logger.warning(
            "Could not connect to NDI after %d attempts. "
            "Falling back to mock sine wave generator.",
            _MAX_RETRIES,
        )
        self._use_mock = True

    def stream_chunks(self) -> Generator[np.ndarray, None, None]:
        """
        Continuously yield audio chunks of exactly CHUNK_SIZE samples.

        Each yielded array is:
          - dtype: float32
          - shape: (CHUNK_SIZE,)
          - values: normalised to [-1.0, 1.0]
          - channel: mono (averaged from multi-channel sources)

        The generator runs indefinitely until the caller breaks out of
        the loop (e.g. on KeyboardInterrupt in main.py).

        Yields
        ------
        np.ndarray
            Audio chunk of shape (CHUNK_SIZE,).
        """
        if self._use_mock:
            logger.info("NDIReceiver: streaming mock audio from '%s'", self.MOCK_AUDIO_PATH)
            while True:
                chunk = self._mock_chunk()
                if chunk is None:
                    logger.info("NDIReceiver: end of mock audio — stopping stream")
                    return   # ends the generator → for-loop in main.py exits cleanly
                yield chunk
            return

        # Real NDI streaming path
        try:
            import NDIlib as ndi
        except ImportError:
            # Should not reach here (caught in connect()), but guard defensively
            logger.error("NDIlib not importable during streaming. Using mock.")
            while True:
                yield self._mock_chunk()
            return

        logger.info("NDIReceiver: streaming from live NDI source")
        while True:
            # ndi.recv_capture_v2 blocks for up to 5000 ms waiting for a frame.
            # It returns (frame_type, video_frame, audio_frame, metadata_frame).
            frame_type, _, audio_frame, _ = ndi.recv_capture_v2(self._receiver, 5000)

            if frame_type == ndi.FRAME_TYPE_AUDIO:
                # Convert NDI audio frame to numpy array.
                # NDI audio is interleaved int32 PCM; convert to float32 [-1, 1].
                raw = np.frombuffer(audio_frame.data, dtype=np.int32).astype(np.float32)
                raw /= 2 ** 31   # normalise 32-bit signed int to [-1, 1]

                # Mix down to mono if multi-channel:
                # Reshape [num_channels * num_samples] → [num_channels, num_samples]
                # then average across channels.
                num_channels = audio_frame.no_channels
                if num_channels > 1:
                    raw = raw.reshape(num_channels, -1).mean(axis=0)

                # Free the NDI frame memory as soon as we've copied the data
                ndi.recv_free_audio_v2(self._receiver, audio_frame)

                # Accumulate into buffer and yield complete CHUNK_SIZE chunks
                self._buffer = np.concatenate([self._buffer, raw])
                while len(self._buffer) >= CHUNK_SIZE:
                    yield self._buffer[:CHUNK_SIZE].copy()
                    self._buffer = self._buffer[CHUNK_SIZE:]

            elif frame_type == ndi.FRAME_TYPE_ERROR:
                logger.error("NDI stream error. Attempting to reconnect ...")
                self._connected = False
                self.connect()
                if self._use_mock:
                    # Reconnect failed — switch to mock stream
                    while True:
                        yield self._mock_chunk()
                    return

    # ------------------------------------------------------------------
    # Mock seek / position API
    # ------------------------------------------------------------------

    def seek(self, seconds: float) -> None:
        """
        Jump to a position in the mock audio stream (seconds from start).
        Safe to call from any thread — Python integer assignment is atomic
        under the GIL. Resets _mock_done so streaming continues after seek.
        """
        if self._mock_audio is None:
            return  # audio not loaded yet; position will be set on load
        pos = int(seconds * SAMPLE_RATE)
        pos = max(0, min(pos, len(self._mock_audio) - 1))
        self._mock_pos  = pos
        self._mock_done = False
        logger.info("Mock audio seeked to %.1f s (sample %d)", seconds, pos)

    @property
    def song_position(self) -> float:
        """Current playback position in the mock audio (seconds)."""
        if self._mock_audio is None:
            return 0.0
        return self._mock_pos / SAMPLE_RATE

    @property
    def song_duration(self) -> float:
        """Total duration of the mock audio file (seconds)."""
        if self._mock_audio is None:
            return 0.0
        return len(self._mock_audio) / SAMPLE_RATE

    def _mock_chunk(self) -> Optional[np.ndarray]:
        """
        Return the next CHUNK_SIZE samples from test_song.mp3, or None when
        the song has finished (no looping).

        Returns
        -------
        np.ndarray or None
            Shape (CHUNK_SIZE,), dtype float32, values in [-1.0, 1.0].
            None signals end-of-song — the caller should stop iterating.
        """
        if self._mock_done:
            return None

        # --- Lazy load ---
        if self._mock_audio is None:
            path = self.MOCK_AUDIO_PATH
            if not os.path.isabs(path):
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                path = os.path.join(project_root, path)

            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Mock audio file not found: {path}\n"
                    f"Place test_song.mp3 at the project root."
                )

            logger.info("Loading mock audio file: %s", path)
            audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            max_val = np.abs(audio).max()
            if max_val > 0:
                audio = audio / max_val
            self._mock_audio = audio.astype(np.float32)
            self._mock_pos   = 0

            duration_s = len(self._mock_audio) / SAMPLE_RATE
            logger.info(
                "Mock audio loaded: %.1f s  (%d samples @ %d Hz)",
                duration_s, len(self._mock_audio), SAMPLE_RATE,
            )

        # --- Slice the next CHUNK_SIZE samples ---
        start = self._mock_pos
        end   = start + CHUNK_SIZE

        if end > len(self._mock_audio):
            # Past the end of the song — yield whatever remains (may be short),
            # then mark done so the next call returns None.
            remaining = len(self._mock_audio) - start
            if remaining > 0:
                chunk = self._mock_audio[start:].copy()
                # Pad with zeros to keep CHUNK_SIZE contract
                chunk = np.concatenate([chunk, np.zeros(CHUNK_SIZE - remaining, dtype=np.float32)])
            else:
                chunk = None
            self._mock_done = True
            progress_pct = 100.0
            logger.info("Mock audio finished — end of song reached")
        else:
            chunk = self._mock_audio[start:end].copy()
            self._mock_pos = end
            progress_pct = 100.0 * end / len(self._mock_audio)

        logger.debug("Mock audio progress: %.1f%%", progress_pct)

        # Pace to real-time: each chunk = CHUNK_DURATION seconds of wall time
        time.sleep(CHUNK_DURATION)

        return chunk
