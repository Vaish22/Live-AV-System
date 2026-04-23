"""
audio/preprocessor.py
---------------------
Converts a raw audio numpy array into a Mel spectrogram tensor
suitable for input to the AST (Audio Spectrogram Transformer) classifier.

Why a Mel spectrogram?
  The human ear perceives pitch logarithmically. Mel-scale frequency bins
  mirror this perception, giving the model a more natural representation
  of musical content than a linear FFT. The AST model was pretrained on
  AudioSet using 128-bin log-Mel filterbank features, so we replicate
  that preprocessing to stay in-distribution.
"""

import logging
from typing import Optional

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

from config.settings import SAMPLE_RATE

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """
    Transforms a raw float32 audio chunk (numpy array) into a
    128-bin log-Mel spectrogram tensor ready for the AST classifier.

    Parameters
    ----------
    sample_rate : int
        Audio sample rate in Hz. Must match the rate the audio was captured at
        and the rate the downstream model expects. Defaults to SAMPLE_RATE from
        settings (16 000 Hz).

    Notes
    -----
    The pipeline for each chunk is:
      1. Apply Hanning window    → reduce spectral leakage at chunk boundaries
      2. Compute Mel spectrogram → frequency-domain representation on Mel scale
      3. Convert to dB scale     → compress dynamic range, improve model stability
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate

        # Build the torchaudio MelSpectrogram transform once at init time.
        # Creating it here (not inside to_mel_spectrogram) avoids re-allocating
        # filterbank matrices on every call — important for real-time performance.
        self._mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,       # FFT window length; 1024/16000 ≈ 64 ms — good resolution
            hop_length=512,   # 50 % overlap between frames; controls time resolution
            n_mels=128,       # 128 Mel bins — matches AudioSet/AST pretraining config
        )

        # AmplitudeToDB converts power spectrogram values to decibels.
        # This logarithmic compression makes quiet and loud features comparably visible.
        self._amplitude_to_db = T.AmplitudeToDB(stype="power", top_db=80)

        logger.debug(
            "AudioPreprocessor initialised: sample_rate=%d, n_mels=128, "
            "n_fft=1024, hop_length=512",
            sample_rate,
        )

    def to_mel_spectrogram(self, audio: np.ndarray) -> torch.Tensor:
        """
        Convert a raw audio chunk to a log-Mel spectrogram tensor.

        Parameters
        ----------
        audio : np.ndarray
            1-D float32 array of audio samples normalised to [-1.0, 1.0].
            Length should be CHUNK_SIZE (32 000 samples at 16 kHz).

        Returns
        -------
        torch.Tensor
            Shape [1, n_mels, time_frames] — the leading 1 is the channel
            dimension expected by the classifier. Values are in dB scale.

        Raises
        ------
        ValueError
            If audio array is empty or contains only NaN/Inf values.
        """
        if audio is None or len(audio) == 0:
            raise ValueError("audio chunk is empty — cannot compute spectrogram")

        # Guard against degenerate inputs that would produce NaN gradients
        if not np.isfinite(audio).all():
            logger.warning("audio chunk contains NaN/Inf — clipping to finite range")
            audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)

        # --- Step 1: Apply Hanning window ---
        # A Hanning (Hann) window tapers the signal to zero at both ends of the
        # chunk. Without this, an abrupt cut at the chunk boundary creates high-
        # frequency "edge artefacts" in the spectrum (Gibbs phenomenon). The
        # window trades a small amount of frequency resolution for a much cleaner
        # spectrum — always the right trade for classification, not analysis.
        hanning_window = np.hanning(len(audio))    # shape: (chunk_size,)
        audio_windowed = audio * hanning_window     # element-wise multiplication

        # --- Step 2: numpy → torch tensor for torchaudio ---
        # torchaudio expects a float32 tensor of shape [channels, samples].
        # We add a leading channel dimension with unsqueeze(0).
        waveform = torch.from_numpy(audio_windowed.astype(np.float32)).unsqueeze(0)
        # shape now: [1, chunk_size]

        # --- Step 3: Compute Mel spectrogram ---
        # MelSpectrogram applies an FFT and projects each frame onto Mel filterbanks.
        # Output shape: [1, n_mels, time_frames]
        mel_spec = self._mel_transform(waveform)

        # --- Step 4: Convert amplitude → dB ---
        # Raw spectral power values span many orders of magnitude.  The dB scale
        # (log10 of power) brings this into a manageable range (~0–80 dB here),
        # which makes the classifier's job easier and avoids gradient instability.
        mel_db = self._amplitude_to_db(mel_spec)

        logger.debug(
            "Mel spectrogram computed: shape=%s, min=%.2f dB, max=%.2f dB",
            mel_db.shape,
            mel_db.min().item(),
            mel_db.max().item(),
        )

        return mel_db  # shape: [1, 128, time_frames]
